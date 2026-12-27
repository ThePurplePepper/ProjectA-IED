"""Spectrogram 2D CNN for IED detection (two-stage peak-centered or sliding-window).

Inspired by Quon et al. (2022, AiED) and Falach et al. (2024, Fig. 3E):
each real contact's waveform (typically ``[-0.5 s, +0.5 s]`` around a Stage-1 candidate peak,
optionally sliced with continuous context padding so STFT edges have zero distortion) is
transformed via a differentiable STFT into a 2-channel time-frequency image:

1. **Standardized log-power** across ``[f_min_hz, f_max_hz]`` (preserves the spectral envelope
   including the 1-10 Hz post-spike slow wave, 15-70 Hz spike band, and 70-200 Hz HFO band).
2. **Baseline-relative spectral perturbation** (``log_power - median_t(log_power)`` per frequency
   bin), removing the contact's 1/f background slope so broadband vertical spike bursts and
   pre/post spectral shifts stand out cleanly.

A compact per-contact 2D residual CNN (GroupNorm-based, so padding and batch composition never
affect outputs) encodes each contact, followed by optional within-shaft ``ShaftConv`` mixing and
masked gated contact attention pooling (or fixed mean/max pooling).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from ied_detector.training.base_model import BaseIEDModel, register_model
from ied_detector.training.models.spatial_cnn import ShaftConv
from ied_detector.training.models.temporal_cnn import encode_contacts, masked_mean


def _norm2d(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, channels), channels)


def _even(n: float, minimum: int = 16) -> int:
    v = max(int(round(n)), minimum)
    return v if v % 2 == 0 else v + 1


class SpectrogramTransform(nn.Module):
    """Differentiable STFT front-end producing ``(N, 2, F, T)`` normalized spectrograms."""

    def __init__(
        self,
        window_samples: int,
        sfreq: float,
        n_fft_ms: float = 256.0,
        hop_ms: float = 20.0,
        f_min_hz: float = 1.0,
        f_max_hz: float = 200.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.window_samples = int(window_samples)
        self.sfreq = float(sfreq)
        self.n_fft = _even(n_fft_ms * self.sfreq / 1000.0, minimum=16)
        self.hop_length = max(int(round(hop_ms * self.sfreq / 1000.0)), 1)
        self.f_min_hz = float(f_min_hz)
        self.f_max_hz = float(f_max_hz)
        self.eps = float(eps)

        self.register_buffer("hann", torch.hann_window(self.n_fft), persistent=False)
        freqs = torch.fft.rfftfreq(self.n_fft, d=1.0 / self.sfreq)
        f_hi = min(self.f_max_hz, self.sfreq / 2.0)
        freq_mask = (freqs >= self.f_min_hz) & (freqs <= f_hi)
        if int(freq_mask.sum()) < 2:
            freq_mask = torch.ones_like(freqs, dtype=torch.bool)
            if len(freq_mask) > 1:
                freq_mask[0] = False
        self.register_buffer("freq_idx", torch.nonzero(freq_mask, as_tuple=False).squeeze(-1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(N, T_in) -> (N, 2, F, T_frames)``."""
        t_in = x.shape[-1]
        n_fft = min(self.n_fft, t_in)
        if n_fft % 2 != 0 and n_fft > 2:
            n_fft -= 1
        hop = min(self.hop_length, max(n_fft // 2, 1))
        win = self.hann if n_fft == self.n_fft else torch.hann_window(n_fft, device=x.device, dtype=x.dtype)

        spec = torch.stft(
            x.float(),
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win.to(device=x.device, dtype=torch.float32),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spec.real.square() + spec.imag.square()

        if n_fft == self.n_fft:
            power = power.index_select(1, self.freq_idx)
        else:
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sfreq, device=x.device)
            f_hi = min(self.f_max_hz, self.sfreq / 2.0)
            keep = (freqs >= self.f_min_hz) & (freqs <= f_hi)
            if int(keep.sum()) >= 2:
                power = power[:, keep]

        # Crop strictly to the central window when continuous context padding was provided
        if t_in > self.window_samples:
            pad = (t_in - self.window_samples) // 2
            n_frames = power.shape[-1]
            frame_centers = torch.arange(n_frames, device=x.device) * hop
            keep_t = (frame_centers >= pad) & (frame_centers <= pad + self.window_samples)
            if int(keep_t.sum()) >= 2:
                power = power[:, :, keep_t]

        log_p = torch.log(power + self.eps)

        # Channel 0: per-contact standardized log-power (preserves envelope & slow-wave power)
        mean0 = log_p.mean(dim=(1, 2), keepdim=True)
        std0 = log_p.std(dim=(1, 2), unbiased=False, keepdim=True).clamp_min(1e-5)
        ch0 = (log_p - mean0) / std0

        # Channel 1: per-frequency baseline-relative spectral perturbation (removes 1/f slope)
        baseline = log_p.median(dim=-1, keepdim=True).values
        rel = log_p - baseline
        std1 = rel.std(dim=(1, 2), unbiased=False, keepdim=True).clamp_min(1e-5)
        ch1 = rel / std1

        return torch.stack([ch0, ch1], dim=1).to(dtype=x.dtype)


class ResBlock2d(nn.Module):
    """Residual 2D convolutional block using per-contact GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _norm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = _norm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _norm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(h + self.shortcut(x))


class SpectrogramEncoder(nn.Module):
    """``(contacts, samples) -> (contacts, embed_dim)`` via STFT + compact 2D ResNet."""

    def __init__(
        self,
        window_samples: int,
        sfreq: float,
        base_channels: int = 16,
        embed_dim: int = 64,
        dropout: float = 0.15,
        n_fft_ms: float = 256.0,
        hop_ms: float = 20.0,
        f_min_hz: float = 1.0,
        f_max_hz: float = 200.0,
    ):
        super().__init__()
        self.stft = SpectrogramTransform(
            window_samples=window_samples,
            sfreq=sfreq,
            n_fft_ms=n_fft_ms,
            hop_ms=hop_ms,
            f_min_hz=f_min_hz,
            f_max_hz=f_max_hz,
        )
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.stem = nn.Sequential(
            nn.Conv2d(2, c1, kernel_size=3, stride=2, padding=1, bias=False),
            _norm2d(c1),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            ResBlock2d(c1, c1, stride=1),
            ResBlock2d(c1, c2, stride=2),
            ResBlock2d(c2, c3, stride=2),
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * c3, embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spec = self.stft(x)
        h = self.blocks(self.stem(spec))
        pooled = torch.cat([h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))], dim=1)
        return self.proj(pooled)


class GatedContactAttention(nn.Module):
    """Masked gated attention pooling over contacts (Ilse et al., 2018)."""

    def __init__(self, embed_dim: int, attn_dim: int = 32):
        super().__init__()
        self.val_proj = nn.Linear(embed_dim, attn_dim)
        self.gate_proj = nn.Linear(embed_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def weights(self, h: torch.Tensor, channel_mask: torch.Tensor) -> torch.Tensor:
        """Return attention weights ``(B, C)`` summing to 1 over real contacts (0 if none)."""
        logits = self.score(torch.tanh(self.val_proj(h)) * torch.sigmoid(self.gate_proj(h))).squeeze(-1)
        has_any = channel_mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(has_any, channel_mask, torch.ones_like(channel_mask))
        logits = logits.masked_fill(~safe_mask, float("-inf"))
        w = torch.softmax(logits, dim=1)
        return w * channel_mask.to(w.dtype)

    def forward(self, h: torch.Tensor, channel_mask: torch.Tensor) -> torch.Tensor:
        w = self.weights(h, channel_mask)
        return (h * w.unsqueeze(-1)).sum(dim=1)


def masked_max(h: torch.Tensor, channel_mask: torch.Tensor) -> torch.Tensor:
    has_any = channel_mask.any(dim=1, keepdim=True)
    m = channel_mask.unsqueeze(-1)
    filled = h.masked_fill(~m, float("-inf"))
    out = filled.amax(dim=1)
    return torch.where(has_any, out, torch.zeros_like(out))


@register_model("spectrogram_cnn")
class SpectrogramCNN(BaseIEDModel):
    """2D Spectrogram CNN for peak-centered two-stage (or windowed) IED detection."""

    def __init__(
        self,
        base_channels: int = 16,
        embed_dim: int = 64,
        head_hidden: int = 32,
        dropout: float = 0.15,
        n_fft_ms: float = 256.0,
        hop_ms: float = 20.0,
        f_min_hz: float = 1.0,
        f_max_hz: float = 200.0,
        spatial_layers: int = 0,
        pool: Literal["attention", "mean", "max"] = "attention",
        attn_dim: int = 32,
        **base_kwargs: Any,
    ):
        super().__init__(**base_kwargs)
        self.embed_dim = embed_dim
        self.pool_mode = pool
        self.encoder = SpectrogramEncoder(
            window_samples=self.hparams.window_samples,
            sfreq=self.hparams.sfreq,
            base_channels=base_channels,
            embed_dim=embed_dim,
            dropout=dropout,
            n_fft_ms=n_fft_ms,
            hop_ms=hop_ms,
            f_min_hz=f_min_hz,
            f_max_hz=f_max_hz,
        )
        self.shaft_layers = nn.ModuleList(ShaftConv(embed_dim, dropout) for _ in range(spatial_layers))
        self.attn_pool = GatedContactAttention(embed_dim, attn_dim) if pool == "attention" else None
        self.head = nn.Sequential(
            nn.Linear(embed_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def _encode_and_mix(
        self,
        x: torch.Tensor,
        channel_mask: torch.Tensor,
        channel_neighbors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = encode_contacts(self.encoder, x, channel_mask, self.embed_dim)
        if self.shaft_layers:
            if channel_neighbors is None:
                raise ValueError("SpectrogramCNN with spatial_layers > 0 requires channel_neighbors")
            for layer in self.shaft_layers:
                h = layer(h, channel_mask, channel_neighbors)
        return h

    def contact_weights(
        self,
        x: torch.Tensor,
        channel_mask: torch.Tensor,
        channel_neighbors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inspect per-contact attention weights ``(B, C)`` (requires ``pool='attention'``)."""
        if self.attn_pool is None:
            raise ValueError(f"contact_weights requires pool='attention', got {self.pool_mode!r}")
        h = self._encode_and_mix(x, channel_mask, channel_neighbors)
        return self.attn_pool.weights(h, channel_mask)

    def forward(
        self,
        x: torch.Tensor,
        channel_mask: torch.Tensor,
        channel_neighbors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self._encode_and_mix(x, channel_mask, channel_neighbors)
        if self.pool_mode == "attention":
            assert self.attn_pool is not None
            pooled = self.attn_pool(h, channel_mask)
        elif self.pool_mode == "max":
            pooled = masked_max(h, channel_mask)
        else:
            pooled = masked_mean(h, channel_mask)
        return self.head(pooled).squeeze(-1)
