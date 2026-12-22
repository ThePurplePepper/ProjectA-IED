"""Model 1: shared per-contact temporal CNN, masked mean pooling, window classifier.

Each contact is encoded independently by the same 1D CNN; contacts do not exchange information
before pooling. Only real (unpadded) contacts are encoded, and normalisation is per contact
(GroupNorm), so padding and batch composition cannot change a window's prediction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from ied_detector.training.base_model import BaseIEDModel, register_model


def _odd(n: float) -> int:
    n = max(int(round(n)), 1)
    return n if n % 2 else n + 1


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, channels), channels)


class TemporalEncoder(nn.Module):
    """``(contacts, samples) -> (contacts, embed_dim)``.

    Multi-scale stem (parallel convolutions with kernels of ``kernel_ms`` milliseconds, covering sharp
    spikes up to slower after-waves), then ``n_blocks`` strided convolutions and global average + max
    pooling over time.
    """

    def __init__(self, sfreq: float, n_filters: int = 16, kernel_ms: Sequence[float] = (15, 50, 150),
                 n_blocks: int = 3, embed_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv1d(1, n_filters, k, stride=2, padding=k // 2)
            for k in (_odd(ms * sfreq / 1000.0) for ms in kernel_ms))
        width = n_filters * len(kernel_ms)
        self.stem = nn.Sequential(_norm(width), nn.GELU())
        self.blocks = nn.Sequential(*(
            nn.Sequential(nn.Conv1d(width, width, 7, stride=2, padding=3), _norm(width), nn.GELU())
            for _ in range(n_blocks)))
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, embed_dim), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([branch(x.unsqueeze(1)) for branch in self.branches], dim=1)
        h = self.blocks(self.stem(h))
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


def encode_contacts(encoder: nn.Module, x: torch.Tensor, channel_mask: torch.Tensor, embed_dim: int) -> torch.Tensor:
    """Apply ``encoder`` to real contacts only; padded positions stay zero. ``(B, C, T) -> (B, C, E)``."""
    h = x.new_zeros(*x.shape[:2], embed_dim)
    if channel_mask.any():
        h[channel_mask] = encoder(x[channel_mask])
    return h


def masked_mean(h: torch.Tensor, channel_mask: torch.Tensor) -> torch.Tensor:
    m = channel_mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp_min(1.0)


@register_model("temporal_cnn")
class TemporalCNN(BaseIEDModel):
    """Model 1: contacts -> shared temporal CNN -> masked mean pooling -> one logit per window."""

    def __init__(self, n_filters: int = 16, kernel_ms: Sequence[float] = (15, 50, 150), n_blocks: int = 3,
                 embed_dim: int = 64, head_hidden: int = 32, dropout: float = 0.1, **base_kwargs: Any):
        super().__init__(**base_kwargs)
        self.embed_dim, self.dropout_rate = embed_dim, dropout
        self.encoder = TemporalEncoder(self.hparams.sfreq, n_filters, kernel_ms, n_blocks, embed_dim, dropout)
        self.head = nn.Sequential(nn.Linear(embed_dim, head_hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, 1))

    def mix_contacts(self, h: torch.Tensor, channel_mask: torch.Tensor,
                     channel_neighbors: torch.Tensor | None) -> torch.Tensor:
        """Hook between encoding and pooling; Model 1 keeps contacts independent."""
        return h

    def forward(self, x: torch.Tensor, channel_mask: torch.Tensor,
                channel_neighbors: torch.Tensor | None = None) -> torch.Tensor:
        h = encode_contacts(self.encoder, x, channel_mask, self.embed_dim)
        h = self.mix_contacts(h, channel_mask, channel_neighbors)
        return self.head(masked_mean(h, channel_mask)).squeeze(-1)
