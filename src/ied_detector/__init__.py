"""IED detection project package."""

from ied_detector.annotation_store import LABELS, AnnotationStore
from ied_detector.data_loader import (
    ArrayRecording,
    BaseRecordingLoader,
    EdfLoader,
    ParquetFileRecording,
    ParquetLoader,
    Recording,
    RecordingInfo,
    discover_recordings,
    generate_synthetic_recording,
    load_recording,
    register_loader,
)
from ied_detector.detector import (
    SIGN_LABELS,
    SIGN_NAMES,
    DetectorConfig,
    rescore_candidates,
    scan_chunk,
    scan_range,
)
from ied_detector.displayer import (
    CANDIDATE_COLUMNS,
    BaseEventDisplayer,
    BidsEventsDisplayer,
    DummyDisplayer,
    SuspectedIEDDisplayer,
)
from ied_detector.spatial import (
    BrainAssets,
    assign_regions,
    channel_positions,
    filter_channels_spatially,
    find_electrodes_file,
    load_brain_assets,
    load_electrodes,
)

__all__ = [
    "LABELS",
    "CANDIDATE_COLUMNS",
    "SIGN_LABELS",
    "SIGN_NAMES",
    "AnnotationStore",
    "ArrayRecording",
    "BaseEventDisplayer",
    "BaseRecordingLoader",
    "BidsEventsDisplayer",
    "BrainAssets",
    "DetectorConfig",
    "DummyDisplayer",
    "EdfLoader",
    "ParquetFileRecording",
    "ParquetLoader",
    "Recording",
    "RecordingInfo",
    "SuspectedIEDDisplayer",
    "assign_regions",
    "channel_positions",
    "discover_recordings",
    "filter_channels_spatially",
    "find_electrodes_file",
    "generate_synthetic_recording",
    "load_brain_assets",
    "load_electrodes",
    "load_recording",
    "register_loader",
    "rescore_candidates",
    "scan_chunk",
    "scan_range",
]
