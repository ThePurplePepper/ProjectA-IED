"""Lightning training foundation: data module, shared base model and model registry."""

from ied_detector.training.base_model import MODEL_REGISTRY, BaseIEDModel, TinyTestModel, register_model
from ied_detector.training.data import DataConfig, IEDDataModule, label_windows, load_or_create_split

__all__ = [
    "MODEL_REGISTRY",
    "BaseIEDModel",
    "DataConfig",
    "IEDDataModule",
    "TinyTestModel",
    "label_windows",
    "load_or_create_split",
    "register_model",
]
