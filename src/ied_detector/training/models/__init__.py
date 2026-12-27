"""IED window classifiers; importing this package registers them in ``MODEL_REGISTRY``."""

from ied_detector.training.models.spatial_cnn import SpatialCNN
from ied_detector.training.models.spectrogram_cnn import SpectrogramCNN, SpectrogramEncoder, SpectrogramTransform
from ied_detector.training.models.temporal_cnn import TemporalCNN, TemporalEncoder

__all__ = ["SpatialCNN", "SpectrogramCNN", "SpectrogramEncoder", "SpectrogramTransform", "TemporalCNN", "TemporalEncoder"]
