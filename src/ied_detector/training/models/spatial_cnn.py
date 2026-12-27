"""Model 2: Model 1 plus a local within-shaft layer before pooling.

The shaft layer is a kernel-3 convolution along each electrode shaft in contact-number order,
expressed through explicit neighbour indices (``channel_neighbors``) rather than tensor position:
each contact combines its own embedding with those of its lower and upper neighbours. Missing
neighbours (shaft ends, missing contacts, unmapped channels, padding) contribute zero, so the layer
never mixes shafts, bridges gaps or reads padded channels.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ied_detector.training.base_model import register_model
from ied_detector.training.models.temporal_cnn import TemporalCNN


def gather_neighbors(h: torch.Tensor, channel_mask: torch.Tensor, channel_neighbors: torch.Tensor) -> torch.Tensor:
    """``(B, C, E) -> (B, C, 2, E)`` neighbour embeddings, zero where there is no real neighbour."""
    b, c, e = h.shape
    idx = channel_neighbors.long()
    valid = (idx >= 0) & (idx < c) & channel_mask.unsqueeze(-1)
    safe = torch.where(valid, idx, torch.zeros_like(idx))
    valid &= torch.gather(channel_mask, 1, safe.reshape(b, -1)).reshape(b, c, 2)
    if h.device.type == "mps" and torch.are_deterministic_algorithms_enabled():
        # MPS gather backward uses nondeterministic scatter; matrix multiplication avoids it.
        adjacency = F.one_hot(safe.reshape(b, -1), num_classes=c).to(h.dtype)
        out = torch.bmm(adjacency, h).reshape(b, c, 2, e)
    else:
        out = torch.gather(h, 1, safe.reshape(b, -1, 1).expand(b, 2 * c, e)).reshape(b, c, 2, e)
    return out * valid.unsqueeze(-1).to(h.dtype)


class ShaftConv(nn.Module):
    """Residual kernel-3 convolution over within-shaft neighbours."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.center = nn.Linear(dim, dim)
        self.lower = nn.Linear(dim, dim, bias=False)
        self.upper = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, channel_mask: torch.Tensor, channel_neighbors: torch.Tensor) -> torch.Tensor:
        nb = gather_neighbors(h, channel_mask, channel_neighbors)
        update = F.gelu(self.center(h) + self.lower(nb[:, :, 0]) + self.upper(nb[:, :, 1]))
        return self.norm(h + self.dropout(update)) * channel_mask.unsqueeze(-1).to(h.dtype)


@register_model("spatial_cnn")
class SpatialCNN(TemporalCNN):
    """Model 2: contacts -> shared temporal CNN -> local shaft CNN -> masked mean pooling -> logit."""

    def __init__(self, spatial_layers: int = 1, **kwargs: Any):
        super().__init__(**kwargs)
        self.shaft_layers = nn.ModuleList(ShaftConv(self.embed_dim, self.dropout_rate)
                                          for _ in range(spatial_layers))

    def mix_contacts(self, h: torch.Tensor, channel_mask: torch.Tensor,
                     channel_neighbors: torch.Tensor | None) -> torch.Tensor:
        if channel_neighbors is None:
            raise ValueError("SpatialCNN requires channel_neighbors (see ied_detector.training.layout)")
        for layer in self.shaft_layers:
            h = layer(h, channel_mask, channel_neighbors)
        return h
