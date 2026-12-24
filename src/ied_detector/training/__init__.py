"""Lightning training foundation: data module, shared base model and model registry."""

from ied_detector.training.base_model import MODEL_REGISTRY, BaseIEDModel, TinyTestModel, register_model
from ied_detector.training.data import DataConfig, IEDDataModule, label_windows, load_or_create_split
from ied_detector.training.layout import ChannelLayout, channel_layout
from ied_detector.training.models import SpatialCNN, TemporalCNN

__all__ = [
    "MODEL_REGISTRY",
    "BaseIEDModel",
    "ChannelLayout",
    "DataConfig",
    "IEDDataModule",
    "SpatialCNN",
    "TemporalCNN",
    "TinyTestModel",
    "channel_layout",
    "label_windows",
    "load_or_create_split",
    "register_model",
]
