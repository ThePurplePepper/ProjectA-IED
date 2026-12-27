"""Lightning training foundation: data module, shared base model and model registry."""

from ied_detector.training.base_model import MODEL_REGISTRY, BaseIEDModel, TinyTestModel, register_model
from ied_detector.training.data import (DataConfig, IEDDataModule, label_candidate_peaks, label_windows,
                                        load_or_create_split, slice_padded_window)
from ied_detector.training.layout import ChannelLayout, channel_layout
from ied_detector.training.models import SpatialCNN, SpectrogramCNN, TemporalCNN

__all__ = [
    "MODEL_REGISTRY",
    "BaseIEDModel",
    "ChannelLayout",
    "DataConfig",
    "IEDDataModule",
    "SpatialCNN",
    "SpectrogramCNN",
    "TemporalCNN",
    "TinyTestModel",
    "channel_layout",
    "label_candidate_peaks",
    "label_windows",
    "load_or_create_split",
    "register_model",
    "slice_padded_window",
]
