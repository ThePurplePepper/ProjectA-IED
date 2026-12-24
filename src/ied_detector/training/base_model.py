"""Shared Lightning behaviour for IED window classifiers.

Subclasses implement ``forward(x, channel_mask, channel_neighbors=None) -> logits`` with ``x`` of shape
``(batch, channels, samples)``, ``channel_mask`` of shape ``(batch, channels)`` and optional
``channel_neighbors`` ``(batch, channels, 2)`` within-shaft neighbour indices (-1 = none; see
:mod:`ied_detector.training.layout`). They return one logit per window. Models that do not use spatial
information ignore ``channel_neighbors``. Architecture-specific layers and hyperparameters belong to
the subclass.
"""

from __future__ import annotations

from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryF1Score

MODEL_REGISTRY: dict[str, type[BaseIEDModel]] = {}


def register_model(name: str):
    def decorator(cls: type[BaseIEDModel]) -> type[BaseIEDModel]:
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


class BaseIEDModel(L.LightningModule):
    """Masked BCE loss, AdamW optimiser and window-level metrics shared by all IED models."""

    def __init__(self, window_samples: int, sfreq: float, lr: float = 1e-3, weight_decay: float = 1e-4,
                 pos_weight: float | None = None):
        super().__init__()
        self.save_hyperparameters()
        metrics = MetricCollection({"auroc": BinaryAUROC(), "auprc": BinaryAveragePrecision(), "f1": BinaryF1Score()})
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def forward(self, x: torch.Tensor, channel_mask: torch.Tensor,
                channel_neighbors: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def batch_logits(self, batch: dict[str, Any]) -> torch.Tensor:
        return self(batch["x"], batch["channel_mask"], batch.get("channel_neighbors")).reshape(-1)

    def _shared_step(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.batch_logits(batch)
        keep = batch["label_mask"]
        logits, y = logits[keep], batch["y"][keep]
        pos_weight = self.hparams.pos_weight
        weight = torch.tensor(pos_weight, device=logits.device) if pos_weight else None
        if logits.numel():
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=weight)
        else:
            loss = logits.sum()
        return loss, logits, y

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        loss, _, _ = self._shared_step(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=len(batch["y"]))
        return loss

    def _eval_step(self, batch: dict[str, Any], stage: str, metrics: MetricCollection) -> None:
        loss, logits, y = self._shared_step(batch)
        self.log(f"{stage}/loss", loss, on_epoch=True, batch_size=len(batch["y"]))
        if logits.numel():
            metrics.update(torch.sigmoid(logits), y.long())
        self.log_dict(metrics, on_epoch=True, on_step=False)

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        self._eval_step(batch, "val", self.val_metrics)

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        self._eval_step(batch, "test", self.test_metrics)

    def predict_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, Any]:
        prob = torch.sigmoid(self.batch_logits(batch))
        return {"prob": prob.cpu(), "recording_key": batch["recording_key"], "start_sec": batch["start_sec"].cpu()}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)


@register_model("tiny_test")
class TinyTestModel(BaseIEDModel):
    """Minimal model for interface and smoke tests only; not a research architecture."""

    def __init__(self, hidden: int = 4, **base_kwargs: Any):
        super().__init__(**base_kwargs)
        self.conv = nn.Conv1d(1, hidden, kernel_size=7, stride=4)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, channel_mask: torch.Tensor,
                channel_neighbors: torch.Tensor | None = None) -> torch.Tensor:
        b, c, t = x.shape
        h = F.relu(self.conv(x.reshape(b * c, 1, t))).mean(-1)
        scores = self.head(h).reshape(b, c).masked_fill(~channel_mask, float("-inf"))
        return scores.max(dim=1).values
