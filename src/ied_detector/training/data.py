"""Windowed IED training data with persistent patient-level splits.

Window-labeling rule (``label_windows``)
-----------------------------------------
Expert marks are points in time. A window ``[start, start + window_sec)`` is

* positive (1) if a mark lies in ``[start + edge_sec, start + window_sec - edge_sec]``;
* unknown (-1) if a mark lies within ``tolerance_sec`` of the window but not in that central region, so
  only part of the discharge may be inside the window;
* negative (0) only if it has no nearby mark *and* lies entirely inside a reviewed interval;
* unknown (-1) otherwise. Unreviewed time is never treated as negative.

Falach et al. (2024) annotated the full exported 1-5 minute segment, so with
``review_coverage="full_recording"`` each recording is one reviewed interval. ``review_overrides`` replaces
that per patient or recording (explicit intervals, or ``[]`` for no reviewed time) where coverage is in doubt. Channel-level coverage
differs between centres (full montage for 10 UCLA patients, mainly medial MTL contacts otherwise), so
targets are window-level only.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import lightning as L
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset

from ied_detector.data_loader import RecordingInfo, discover_recordings, load_recording
from ied_detector.detector import DetectorConfig, rescore_candidates, scan_range
from ied_detector.displayer import BidsEventsDisplayer
from ied_detector.signal_utils import bandpass, notch, to_bipolar
from ied_detector.training.layout import NO_NEIGHBOR, ChannelLayout, channel_layout

log = logging.getLogger(__name__)

SPLIT_FORMAT_VERSION = 1
PARTITIONS = ("train", "val", "test")
POSITIVE, NEGATIVE, UNKNOWN = 1, 0, -1
Transform = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class DataConfig:
    root: str = "data/ieeg_ieds_bids"
    split_path: str = "outputs/splits/falach_patients_seed0.json"
    split_seed: int = 0
    val_fraction: float = 0.2
    test_fraction: float = 0.2
    subjects: list[str] | None = None
    window_sec: float = 1.0
    stride_sec: float = 0.5
    context_pad_sec: float = 0.0  # extra continuous context on each side (e.g. STFT margin)
    sampling_mode: Literal["grid", "v4_candidates"] = "grid"
    stage1_floor_score: float = 0.20  # permissive Stage-1 v4 floor when sampling_mode="v4_candidates"
    stage1_confidence_threshold: float | None = None  # optional calibrated v4 confidence filter for Stage 1
    stage1_match_tol_sec: float = 0.25  # max peak-to-onset distance to mark a Stage-1 candidate positive
    stage1_include_missed_positives: bool = True  # train-only: add expert onsets missed by Stage 1
    train_jitter_sec: float = 0.0  # train-only random temporal shift (±sec) for peak-centered robustness
    label_edge_sec: float = 0.1
    label_tolerance_sec: float = 0.25
    review_coverage: Literal["full_recording", "none"] = "full_recording"
    # subject id or recording key -> reviewed [start_sec, end_sec] intervals ([] = nothing reviewed)
    review_overrides: dict[str, list[list[float]]] | None = None
    unmapped_channels: Literal["isolate", "error"] = "isolate"  # channels without a shaft position
    include_unknown: bool = False
    sfreq: float = 1000.0
    reference: Literal["as_recorded", "bipolar"] = "as_recorded"
    l_freq: float | None = 0.5
    h_freq: float | None = 200.0
    notch: bool = True
    normalize: Literal["recording", "train", "none"] = "recording"
    batch_size: int = 64
    num_workers: int = 0

    @property
    def window_samples(self) -> int:
        return int(round(self.window_sec * self.sfreq))

    @property
    def context_pad_samples(self) -> int:
        return int(round(self.context_pad_sec * self.sfreq))

    @property
    def input_samples(self) -> int:
        return self.window_samples + 2 * self.context_pad_samples


# ---------------------------------------------------------------------------- annotations and labels


@dataclass
class RecordingAnnotations:
    onsets: np.ndarray
    reviewed: list[tuple[float, float]]
    event_channels: list[list[str]] = field(default_factory=list)


def read_annotations(info: RecordingInfo, duration_sec: float, ch_names: Sequence[str],
                     review_coverage: str = "full_recording", match_tol_sec: float = 0.5) -> RecordingAnnotations:
    """Read the original expert onsets (not display-window centres) and their channels from BIDS files."""
    reviewed = [(0.0, float(duration_sec))] if review_coverage == "full_recording" else []
    events_path = BidsEventsDisplayer.events_path(info.path)
    if not events_path.exists():
        return RecordingAnnotations(np.empty(0), [])
    onsets = pd.read_csv(events_path, sep="\t")["onset"].to_numpy(dtype=np.float64)
    interp = BidsEventsDisplayer()._interpretation(info.path)
    known = set(ch_names)
    event_channels: list[list[str]] = []
    for onset in onsets:
        chans: list[str] = []
        if interp is not None and len(interp):
            j = (interp["time_in_sec"] - onset).abs().idxmin()
            if abs(interp.at[j, "time_in_sec"] - onset) <= match_tol_sec:
                chans = [c for c in str(interp.at[j, "chans"]).split() if c in known]
        event_channels.append(chans)
    return RecordingAnnotations(onsets, reviewed, event_channels)


def label_windows(starts: np.ndarray, window_sec: float, onsets: np.ndarray,
                  reviewed: Sequence[tuple[float, float]], edge_sec: float, tolerance_sec: float) -> np.ndarray:
    """Return int8 labels (1 positive, 0 negative, -1 unknown) for windows starting at ``starts``."""
    starts = np.asarray(starts, dtype=np.float64)
    ends = starts + window_sec
    labels = np.full(len(starts), UNKNOWN, dtype=np.int8)
    in_review = np.zeros(len(starts), dtype=bool)
    for lo, hi in reviewed:
        in_review |= (starts >= lo) & (ends <= hi)
    labels[in_review] = NEGATIVE
    onsets = np.sort(np.asarray(onsets, dtype=np.float64))
    if len(onsets):
        def any_in(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
            return np.searchsorted(onsets, hi, side="right") > np.searchsorted(onsets, lo, side="left")

        labels[any_in(starts - tolerance_sec, ends + tolerance_sec)] = UNKNOWN
        labels[any_in(starts + edge_sec, ends - edge_sec)] = POSITIVE
    return labels


def label_candidate_peaks(peaks: np.ndarray, onsets: np.ndarray, reviewed: Sequence[tuple[float, float]],
                          match_tol_sec: float, exclusion_tol_sec: float) -> np.ndarray:
    """Return int8 labels (1 positive, 0 negative, -1 unknown) for peak-centered Stage-1 candidates."""
    peaks = np.asarray(peaks, dtype=np.float64)
    labels = np.full(len(peaks), UNKNOWN, dtype=np.int8)
    in_review = np.zeros(len(peaks), dtype=bool)
    for lo, hi in reviewed:
        in_review |= (peaks >= lo) & (peaks <= hi)
    labels[in_review] = NEGATIVE
    onsets = np.sort(np.asarray(onsets, dtype=np.float64))
    if len(onsets) and len(peaks):
        excl = max(float(match_tol_sec), float(exclusion_tol_sec))

        def any_within(tol: float) -> np.ndarray:
            return np.searchsorted(onsets, peaks + tol, side="right") > np.searchsorted(onsets, peaks - tol, side="left")

        labels[any_within(excl)] = UNKNOWN
        labels[any_within(float(match_tol_sec))] = POSITIVE
    return labels


def slice_padded_window(data: np.ndarray, start_sample: int, window_samples: int,
                        pad_samples: int = 0) -> np.ndarray:
    """Slice ``[start - pad, start + window + pad)`` from continuous ``data``, edge-padding only at ends."""
    total = window_samples + 2 * pad_samples
    lo = start_sample - pad_samples
    hi = lo + total
    n_samples = data.shape[1]
    if lo >= 0 and hi <= n_samples:
        return data[:, lo:hi]
    clamped_lo = max(lo, 0)
    clamped_hi = min(hi, n_samples)
    if clamped_lo >= clamped_hi:
        return np.zeros((data.shape[0], total), dtype=data.dtype)
    chunk = data[:, clamped_lo:clamped_hi]
    left_pad = clamped_lo - lo
    right_pad = hi - clamped_hi
    return np.pad(chunk, ((0, 0), (left_pad, right_pad)), mode="edge")


# ---------------------------------------------------------------------------- patient-level split


def make_patient_split(patients: Sequence[str], seed: int, val_fraction: float,
                       test_fraction: float) -> dict[str, list[str]]:
    patients = sorted(set(patients))
    n = len(patients)
    n_test = max(int(round(test_fraction * n)), 1) if test_fraction > 0 else 0
    n_val = max(int(round(val_fraction * n)), 1) if val_fraction > 0 else 0
    if n - n_test - n_val < 1:
        raise ValueError(f"Too few patients ({n}) for val_fraction={val_fraction}, test_fraction={test_fraction}")
    order = [patients[i] for i in np.random.default_rng(seed).permutation(n)]
    return {"train": sorted(order[n_test + n_val:]), "val": sorted(order[n_test:n_test + n_val]),
            "test": sorted(order[:n_test])}


def validate_split(split: dict[str, Any], recordings: dict[str, str]) -> None:
    """Reject overlapping partitions, unassigned patients and recordings whose patient identity changed."""
    seen: dict[str, str] = {}
    for name in PARTITIONS:
        for patient in split["patients"].get(name, []):
            if patient in seen:
                raise ValueError(f"Patient {patient!r} appears in both {seen[patient]!r} and {name!r}")
            seen[patient] = name
    stored = split.get("recordings", {})
    for key, patient in stored.items():
        if patient not in seen:
            raise ValueError(f"Saved recording {key!r} maps to unassigned patient {patient!r}")
    for key, patient in recordings.items():
        if key in stored and stored[key] != patient:
            raise ValueError(f"Recording {key!r} was saved for patient {stored[key]!r} but now resolves to {patient!r}")
        if patient not in seen:
            raise ValueError(f"Patient {patient!r} ({key}) is not in the saved split; create a new split file")


def split_version(split: dict[str, Any]) -> str:
    payload = json.dumps({k: split[k] for k in ("patients", "recordings")}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def load_or_create_split(path: str | Path, recordings: dict[str, str], seed: int,
                         val_fraction: float, test_fraction: float) -> dict[str, Any]:
    """Load the split at ``path`` or create and save it. ``recordings`` maps recording key -> patient."""
    path = Path(path)
    params = {"seed": seed, "val_fraction": val_fraction, "test_fraction": test_fraction}
    if path.exists():
        split = json.loads(path.read_text(encoding="utf-8"))
        stored = {k: split.get(k) for k in params}
        if stored != params:
            raise ValueError(f"Split {path} was created with {stored}, but config requests {params}; "
                             "use a different split_path")
    else:
        split = {
            "format_version": SPLIT_FORMAT_VERSION,
            **params,
            "patients": make_patient_split(list(recordings.values()), seed, val_fraction, test_fraction),
            "recordings": dict(sorted(recordings.items())),
        }
    validate_split(split, recordings)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
        log.info("Created patient split %s", path)
    return split


# ---------------------------------------------------------------------------- preprocessing and dataset


def preprocess(data: np.ndarray, ch_names: list[str], sfreq: float, cfg: DataConfig,
               line_freq: float | None) -> tuple[np.ndarray, list[str]]:
    """Resample, notch, band-pass, re-reference and (optionally) per-recording robust z-score."""
    data = np.asarray(data, dtype=np.float64)
    if not np.isclose(sfreq, cfg.sfreq):
        up, down = int(round(cfg.sfreq)), int(round(sfreq))
        g = np.gcd(up, down)
        data = resample_poly(data, up // g, down // g, axis=-1)
    if cfg.notch:
        data = notch(data, cfg.sfreq, freq=line_freq or 50.0)
    data = bandpass(data, cfg.sfreq, cfg.l_freq, cfg.h_freq)
    if cfg.reference == "bipolar":
        data, ch_names, _ = to_bipolar(data, ch_names)
    if cfg.normalize == "recording" and data.size:
        med = np.median(data, axis=-1, keepdims=True)
        mad = np.median(np.abs(data - med), axis=-1, keepdims=True) * 1.4826
        data = (data - med) / np.where(mad > 0, mad, 1.0)
    return data.astype(np.float32), list(ch_names)


@dataclass
class PreparedRecording:
    key: str
    subject_id: str
    data: np.ndarray
    ch_names: list[str]
    starts: np.ndarray
    labels: np.ndarray
    annotations: RecordingAnnotations
    layout: ChannelLayout | None = None

    def __post_init__(self) -> None:
        if self.layout is None:
            self.layout = channel_layout(self.ch_names)


class WindowDataset(Dataset):
    """Multichannel windows over prepared recordings; one item per (recording, window start)."""

    def __init__(self, recordings: list[PreparedRecording], cfg: DataConfig, transform: Transform | None = None,
                 scale: tuple[float, float] = (0.0, 1.0), is_train: bool = False):
        self.recordings = recordings
        self.cfg = cfg
        self.transform = transform
        self.scale = scale
        self.is_train = is_train
        index = []
        for r_idx, rec in enumerate(recordings):
            keep = np.ones(len(rec.labels), bool) if cfg.include_unknown else rec.labels != UNKNOWN
            index.extend((r_idx, int(w)) for w in np.flatnonzero(keep))
        self.index = np.asarray(index, dtype=np.int64).reshape(-1, 2)

    def __len__(self) -> int:
        return len(self.index)

    @property
    def labels(self) -> np.ndarray:
        return np.array([self.recordings[r].labels[w] for r, w in self.index], dtype=np.int8)

    def window_table(self) -> pd.DataFrame:
        """One row per item, to map predictions back to recordings and time."""
        return pd.DataFrame([{
            "item": i,
            "recording_key": self.recordings[r].key,
            "subject_id": self.recordings[r].subject_id,
            "start_sec": float(self.recordings[r].starts[w]),
            "end_sec": float(self.recordings[r].starts[w] + self.cfg.window_sec),
            "label": int(self.recordings[r].labels[w]),
        } for i, (r, w) in enumerate(self.index)])

    def __getitem__(self, i: int) -> dict[str, Any]:
        r, w = self.index[i]
        rec = self.recordings[r]
        start_sec = float(rec.starts[w])
        start = int(round(start_sec * self.cfg.sfreq))
        if self.is_train and self.cfg.train_jitter_sec > 0.0:
            max_shift = int(round(self.cfg.train_jitter_sec * self.cfg.sfreq))
            if max_shift > 0:
                start += int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        mean, std = self.scale
        raw_x = slice_padded_window(rec.data, start, self.cfg.window_samples, self.cfg.context_pad_samples)
        x = (raw_x - mean) / std
        label = int(rec.labels[w])
        item = {
            "x": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "y": torch.tensor(float(max(label, 0))),
            "label_mask": torch.tensor(label != UNKNOWN),
            "recording_index": torch.tensor(int(r)),
            "start_sample": torch.tensor(start),
            "start_sec": torch.tensor(start_sec, dtype=torch.float64),
            "sfreq": torch.tensor(self.cfg.sfreq, dtype=torch.float64),
            "recording_key": rec.key,
            "subject_id": rec.subject_id,
            "channel_names": list(rec.ch_names),
            "channel_neighbors": torch.from_numpy(rec.layout.neighbors),
        }
        return self.transform(item) if self.transform else item


def collate_windows(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-pad to the largest channel count in the batch; ``channel_mask`` marks real channels.

    ``channel_neighbors`` ``(batch, channels, 2)`` holds within-shaft neighbour indices (-1 for none and
    for padding); see :mod:`ied_detector.training.layout`.
    """
    n_ch = max(it["x"].shape[0] for it in items)
    x = torch.zeros(len(items), n_ch, items[0]["x"].shape[1], dtype=torch.float32)
    mask = torch.zeros(len(items), n_ch, dtype=torch.bool)
    neighbors = torch.full((len(items), n_ch, 2), NO_NEIGHBOR, dtype=torch.long)
    for b, it in enumerate(items):
        c = it["x"].shape[0]
        x[b, :c] = it["x"]
        mask[b, :c] = True
        neighbors[b, :c] = it["channel_neighbors"]
    batch: dict[str, Any] = {"x": x, "channel_mask": mask, "channel_neighbors": neighbors}
    for key in ("y", "label_mask", "recording_index", "start_sample", "start_sec", "sfreq"):
        batch[key] = torch.stack([it[key] for it in items])
    for key in ("recording_key", "subject_id", "channel_names"):
        batch[key] = [it[key] for it in items]
    return batch


class IEDDataModule(L.LightningDataModule):
    """BIDS (Falach) windows with a persistent, seeded patient-level split.

    ``train_transform`` is applied to training items only (hook for future augmentations).
    ``normalize="train"`` fits a global mean/std on training patients only; it is saved in checkpoints.
    """

    def __init__(self, config: DataConfig | dict[str, Any] | None = None, train_transform: Transform | None = None):
        super().__init__()
        self.cfg = config if isinstance(config, DataConfig) else DataConfig(**(config or {}))
        self.train_transform = train_transform
        self.split: dict[str, Any] | None = None
        self.scale: tuple[float, float] | None = None
        self.datasets: dict[str, WindowDataset] = {}
        self._infos: dict[str, RecordingInfo] = {}

    @property
    def window_samples(self) -> int:
        return self.cfg.window_samples

    def transfer_batch_to_device(self, batch: dict[str, Any], device: torch.device,
                                 dataloader_idx: int) -> dict[str, Any]:
        # MPS cannot store float64; timing metadata is not used by the model and must retain its precision.
        metadata = {key: batch[key] for key in ("start_sec", "sfreq")}
        inputs = {key: value for key, value in batch.items() if key not in metadata}
        return {**super().transfer_batch_to_device(inputs, device, dataloader_idx), **metadata}

    def _discover(self) -> dict[str, RecordingInfo]:
        root = Path(self.cfg.root)
        infos = [i for i in discover_recordings(root) if i.recording_id.endswith("_ieeg")]
        if self.cfg.subjects is not None:
            wanted = set(self.cfg.subjects)
            infos = [i for i in infos if i.subject_id in wanted]
        if not infos:
            raise FileNotFoundError(f"No BIDS *_ieeg recordings found under {root}")
        participants = root / "participants.tsv"
        if participants.exists():
            listed = set(pd.read_csv(participants, sep="\t")["participant_id"].astype(str))
            missing = sorted({i.subject_id for i in infos} - listed)
            if missing:
                raise ValueError(f"Recordings for patients missing from participants.tsv: {missing}")
        return {i.key: i for i in infos}

    def _prepare(self, info: RecordingInfo, partition: str = "train") -> PreparedRecording:
        rec = load_recording(info)
        _, raw, ch_names = rec.get_window(0.0, rec.duration_sec)
        data, ch_names = preprocess(raw, ch_names, rec.sfreq, self.cfg, rec.line_freq)
        duration = data.shape[1] / self.cfg.sfreq
        ann = read_annotations(info, duration, rec.ch_names, self.cfg.review_coverage)
        overrides = self.cfg.review_overrides or {}
        override = overrides.get(info.key, overrides.get(info.subject_id))
        if override is not None:
            ann.reviewed = [(float(lo), min(float(hi), duration)) for lo, hi in override]
        layout = channel_layout(ch_names)
        if layout.unmapped:
            msg = f"{info.key}: {len(layout.unmapped)} channel(s) without a within-shaft position: {layout.unmapped}"
            if self.cfg.unmapped_channels == "error":
                raise ValueError(msg)
            log.warning("%s (isolated from spatial layers)", msg)
        if self.cfg.sampling_mode == "v4_candidates":
            det_cfg = DetectorConfig(
                floor_score=self.cfg.stage1_floor_score,
                bipolar=(self.cfg.reference == "bipolar"),
                line_freq=rec.line_freq,
            )
            cand_df = scan_range(rec, cfg=det_cfg)
            if self.cfg.stage1_confidence_threshold is not None and not cand_df.empty:
                filt_cfg = DetectorConfig(
                    floor_score=self.cfg.stage1_floor_score,
                    confidence_threshold=float(self.cfg.stage1_confidence_threshold),
                    bipolar=(self.cfg.reference == "bipolar"),
                    line_freq=rec.line_freq,
                )
                cand_df = rescore_candidates(cand_df, filt_cfg, apply_filters=True)
            peaks = cand_df["peak_sec"].to_numpy(dtype=np.float64) if not cand_df.empty else np.empty(0, dtype=np.float64)
            peaks = peaks[(peaks >= 0.0) & (peaks <= duration)]
            if partition == "train" and self.cfg.stage1_include_missed_positives and len(ann.onsets):
                onsets = np.asarray(ann.onsets, dtype=np.float64)
                onsets = onsets[(onsets >= 0.0) & (onsets <= duration)]
                if len(peaks):
                    missed = [t for t in onsets if np.min(np.abs(peaks - t)) > self.cfg.stage1_match_tol_sec]
                else:
                    missed = list(onsets)
                if missed:
                    peaks = np.sort(np.concatenate([peaks, np.asarray(missed, dtype=np.float64)]))
            starts = peaks - self.cfg.window_sec / 2.0
            labels = label_candidate_peaks(
                peaks, ann.onsets, ann.reviewed,
                match_tol_sec=self.cfg.stage1_match_tol_sec,
                exclusion_tol_sec=self.cfg.label_tolerance_sec,
            )
        else:
            starts = np.arange(0.0, duration - self.cfg.window_sec + 1e-9, self.cfg.stride_sec)
            labels = label_windows(starts, self.cfg.window_sec, ann.onsets, ann.reviewed,
                                   self.cfg.label_edge_sec, self.cfg.label_tolerance_sec)
        return PreparedRecording(info.key, info.subject_id, data, ch_names, starts, labels, ann, layout)

    def setup(self, stage: str | None = None) -> None:
        if self.split is None:
            self._infos = self._discover()
            self.split = load_or_create_split(
                self.cfg.split_path, {k: i.subject_id for k, i in self._infos.items()},
                self.cfg.split_seed, self.cfg.val_fraction, self.cfg.test_fraction)
        stage_parts = {"fit": ("train", "val"), "validate": ("val",), "test": ("test",), "predict": ("test",)}
        names = stage_parts.get(stage, PARTITIONS) if stage else PARTITIONS
        if self.cfg.normalize == "train" and self.scale is None:
            names = ("train", *names)
        for name in dict.fromkeys(names):
            if name in self.datasets:
                continue
            patients = set(self.split["patients"][name])
            prepared = [self._prepare(i, partition=name) for i in self._infos.values() if i.subject_id in patients]
            if name == "train" and self.cfg.normalize == "train" and self.scale is None:
                self.scale = _fit_scale(prepared)
            self.datasets[name] = WindowDataset(
                prepared, self.cfg, self.train_transform if name == "train" else None, is_train=(name == "train"))
        for ds in self.datasets.values():
            ds.scale = self.scale or (0.0, 1.0)

    def _loader(self, name: str, shuffle: bool) -> DataLoader:
        return DataLoader(self.datasets[name], batch_size=self.cfg.batch_size, shuffle=shuffle,
                          num_workers=self.cfg.num_workers, collate_fn=collate_windows)

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val", False)

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", False)

    def predict_dataloader(self) -> DataLoader:
        return self._loader("test", False)

    def train_pos_weight(self) -> float:
        labels = self.datasets["train"].labels
        return float((labels == NEGATIVE).sum()) / max(int((labels == POSITIVE).sum()), 1)

    def data_version(self) -> str:
        """Hash of the split, annotation files and settings that affect windows, labels and inputs."""
        h = hashlib.sha256(split_version(self.split).encode())
        settings = {k: v for k, v in asdict(self.cfg).items()
                    if k not in ("root", "split_path", "batch_size", "num_workers")}
        h.update(json.dumps(settings, sort_keys=True).encode())
        for key in sorted(self._infos):
            h.update(key.encode())
            events = BidsEventsDisplayer.events_path(self._infos[key].path)
            if events.exists():
                h.update(events.read_bytes())
        return h.hexdigest()[:12]

    def summary(self) -> dict[str, Any]:
        """Counts and versions only; no patient identifiers or paths."""
        out: dict[str, Any] = {"split_version": split_version(self.split), "data_version": self.data_version()}
        for name in PARTITIONS:
            out[f"{name}/patients"] = len(self.split["patients"][name])
            if name in self.datasets:
                labels = self.datasets[name].labels
                out[f"{name}/windows"] = len(labels)
                out[f"{name}/positive_windows"] = int((labels == POSITIVE).sum())
                recs = self.datasets[name].recordings
                out[f"{name}/unmapped_channels"] = sum(len(r.layout.unmapped) for r in recs)
                out[f"{name}/reviewed_hours"] = sum(hi - lo for r in recs for lo, hi in r.annotations.reviewed) / 3600
        out["review_overrides"] = len(self.cfg.review_overrides or {})
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"scale": self.scale, "split_version": split_version(self.split) if self.split else None}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.scale = tuple(state["scale"]) if state.get("scale") is not None else None


def _fit_scale(recordings: list[PreparedRecording]) -> tuple[float, float]:
    total = sum(r.data.size for r in recordings)
    if total == 0:
        return 0.0, 1.0
    mean = sum(float(r.data.sum(dtype=np.float64)) for r in recordings) / total
    var = sum(float(((r.data - mean) ** 2).sum(dtype=np.float64)) for r in recordings) / total
    return mean, float(np.sqrt(var)) or 1.0
