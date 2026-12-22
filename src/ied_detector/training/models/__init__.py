"""IED window classifiers; importing this package registers them in ``MODEL_REGISTRY``."""

from ied_detector.training.models.spatial_cnn import SpatialCNN
from ied_detector.training.models.temporal_cnn import TemporalCNN, TemporalEncoder

__all__ = ["SpatialCNN", "TemporalCNN", "TemporalEncoder"]
