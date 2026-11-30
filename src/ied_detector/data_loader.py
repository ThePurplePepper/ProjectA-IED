"""Recording discovery and loading.

Loaders are dispatched by file extension through ``LOADER_REGISTRY`` (parquet and EDF are
built in); new formats can be added by registering another ``BaseRecordingLoader`` subclass
without touching the GUI.

Supported on-disk layouts (searched recursively)::

    data/
    ├── <subject_id>/<recording_id>.parquet
    ├── <recording_id>.parquet                          # subject_id falls back to the file stem
    └── <bids_root>/sub-XX/ieeg/sub-XX_..._ieeg.edf     # subject_id = "sub-XX" (BIDS entity)
"""

from __future__ import annotations

import dataclasses
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_DATA_DIR = Path("data")
SFREQ_METADATA_KEYS = ("sfreq", "sampling_rate", "fs")
_BIDS_SUBJECT_RE = re.compile(r"^(sub-[A-Za-z0-9]+)")


@dataclass(frozen=True)
class RecordingInfo:
    """Lightweight pointer to a recording file found on disk."""

    subject_id: str
    recording_id: str
    path: Path

    @property
    def key(self) -> str:
        return f"{self.subject_id}/{self.recording_id}"


class Recording(ABC):
    """Multi-channel recording with random access to time windows."""

    def __init__(self, info: RecordingInfo, ch_names: list[str], sfreq: float, n_samples: int, t0: float = 0.0):
        self.info = info
        self.ch_names = list(ch_names)
        self.sfreq = float(sfreq)
        self.n_samples = int(n_samples)
        self.t0 = float(t0)

    @property
    def subject_id(self) -> str:
        return self.info.subject_id

    @property
    def recording_id(self) -> str:
        return self.info.recording_id

    @property
    def duration_sec(self) -> float:
        return self.n_samples / self.sfreq

    @abstractmethod
    def _read(self, start: int, stop: int, channels: list[str]) -> np.ndarray:
        """Return array of shape (n_channels, stop - start)."""

    def get_window(
        self, tmin: float, tmax: float, channels: list[str] | None = None
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return ``(times, data, channels)`` for ``[tmin, tmax)`` seconds (relative to recording start).

        The window is clipped to the recording bounds. ``data`` has shape (n_channels, n_samples).
        """
        channels = list(channels) if channels is not None else self.ch_names
        unknown = set(channels) - set(self.ch_names)
        if unknown:
            raise KeyError(f"Unknown channels: {sorted(unknown)}")
        start = int(np.clip(np.floor(tmin * self.sfreq), 0, self.n_samples))
        stop = int(np.clip(np.ceil(tmax * self.sfreq), start, self.n_samples))
        data = self._read(start, stop, channels)
        times = np.arange(start, stop) / self.sfreq
        return times, data, channels


class ArrowRecording(Recording):
    """Recording backed by a wide (sample x channel) Arrow table; slicing is zero-copy."""

    def __init__(self, info: RecordingInfo, table: pa.Table, ch_names: list[str], sfreq: float, t0: float = 0.0):
        super().__init__(info, ch_names, sfreq, table.num_rows, t0)
        self._table = table

    def _read(self, start: int, stop: int, channels: list[str]) -> np.ndarray:
        sliced = self._table.slice(start, stop - start).select(channels)
        if not channels:
            return np.empty((0, stop - start), dtype=np.float32)
        return np.vstack([col.to_numpy().astype(np.float32, copy=False) for col in sliced.columns])


class ArrayRecording(Recording):
    """Recording fully held in memory as a (n_channels, n_samples) array."""

    def __init__(self, info: RecordingInfo, data: np.ndarray, ch_names: list[str], sfreq: float, t0: float = 0.0):
        super().__init__(info, ch_names, sfreq, data.shape[1], t0)
        self._data = data
        self._index = {ch: i for i, ch in enumerate(self.ch_names)}

    def _read(self, start: int, stop: int, channels: list[str]) -> np.ndarray:
        return self._data[[self._index[ch] for ch in channels], start:stop]


class BaseRecordingLoader(ABC):
    """Interface for format-specific loaders."""

    extensions: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def load(self, info: RecordingInfo) -> Recording: ...


@dataclass
class ParquetLoader(BaseRecordingLoader):
    """Load recordings stored as parquet.

    Layouts
    -------
    ``wide`` (default): one row per sample, one column per channel, optional ``time_column``.
    ``long``: columns ``time_column``, ``channel_column``, ``value_column`` (tidy format).

    The sampling rate is resolved in this order: parquet key-value metadata
    (``sfreq`` / ``sampling_rate`` / ``fs``), median diff of ``time_column``, ``fallback_sfreq``.
    """

    extensions: ClassVar[tuple[str, ...]] = (".parquet", ".pq")

    layout: Literal["wide", "long"] = "wide"
    time_column: str = "time"
    channel_column: str = "channel"
    value_column: str = "value"
    fallback_sfreq: float | None = None
    exclude_columns: tuple[str, ...] = field(default_factory=tuple)

    def load(self, info: RecordingInfo) -> Recording:
        table = pq.read_table(info.path, memory_map=True)
        meta = _decode_metadata(table.schema.metadata)
        if self.layout == "long":
            table = self._long_to_wide(table)
        elif {self.channel_column, self.value_column} <= set(table.column_names):
            raise ValueError(
                f"{info.path.name} has '{self.channel_column}'/'{self.value_column}' columns; it looks like a "
                "long-layout file - set layout='long'."
            )

        times = None
        if self.time_column in table.column_names:
            times = table.column(self.time_column).to_numpy()
            table = table.drop_columns([self.time_column])

        ch_names = [
            name
            for name, typ in zip(table.column_names, table.schema.types)
            if name not in self.exclude_columns and (pa.types.is_floating(typ) or pa.types.is_integer(typ))
        ]
        if not ch_names:
            raise ValueError(f"No numeric channel columns found in {info.path}")
        sfreq = self._resolve_sfreq(meta, times, info.path)
        t0 = float(times[0]) if times is not None and len(times) else 0.0
        subject_id = str(meta.get("subject_id", info.subject_id))
        info = RecordingInfo(subject_id=subject_id, recording_id=info.recording_id, path=info.path)
        return ArrowRecording(info, table.select(ch_names), ch_names, sfreq, t0)

    def _long_to_wide(self, table: pa.Table) -> pa.Table:
        df = table.to_pandas()
        wide = df.pivot_table(
            index=self.time_column, columns=self.channel_column, values=self.value_column, sort=True
        )
        wide.columns = [str(c) for c in wide.columns]
        return pa.Table.from_pandas(wide.reset_index(), preserve_index=False)

    def _resolve_sfreq(self, meta: dict[str, Any], times: np.ndarray | None, path: Path) -> float:
        for key in SFREQ_METADATA_KEYS:
            if key in meta:
                return float(meta[key])
        if times is not None and len(times) > 1:
            dt = np.median(np.diff(times.astype(np.float64)))
            if dt > 0:
                return float(round(1.0 / dt, 6))
        if self.fallback_sfreq:
            return float(self.fallback_sfreq)
        raise ValueError(
            f"Cannot determine sampling rate for {path}: add 'sfreq' parquet metadata, "
            f"a '{self.time_column}' column, or set a fallback sfreq."
        )


@dataclass
class EdfLoader(BaseRecordingLoader):
    """Load EDF/EDF+ recordings (e.g. BIDS iEEG) via MNE; signals are returned in µV, fully in memory."""

    extensions: ClassVar[tuple[str, ...]] = (".edf",)

    exclude_channels: tuple[str, ...] = field(default_factory=tuple)

    def load(self, info: RecordingInfo) -> Recording:
        import mne

        raw = mne.io.read_raw_edf(info.path, preload=True, verbose="ERROR")
        if self.exclude_channels:
            raw.drop_channels([ch for ch in self.exclude_channels if ch in raw.ch_names])
        data = (raw.get_data() * 1e6).astype(np.float32)
        return ArrayRecording(info, data, list(raw.ch_names), raw.info["sfreq"])


LOADER_REGISTRY: dict[str, type[BaseRecordingLoader]] = {}


def register_loader(loader_cls: type[BaseRecordingLoader]) -> None:
    """Register a loader class for all of its extensions."""
    for ext in loader_cls.extensions:
        LOADER_REGISTRY[ext.lower()] = loader_cls


register_loader(ParquetLoader)
register_loader(EdfLoader)


def _subject_id(path: Path, root: Path) -> str:
    """BIDS ``sub-XX`` entity from the filename/path if present, else parent folder, else file stem."""
    for part in (path.name, *reversed(path.relative_to(root).parts[:-1])):
        if m := _BIDS_SUBJECT_RE.match(part):
            return m.group(1)
    return path.parent.name if path.parent != root else path.stem


def discover_recordings(root: str | Path = DEFAULT_DATA_DIR) -> list[RecordingInfo]:
    """Find all supported recordings under ``root`` (searched recursively; ``derivatives/`` is skipped)."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.rglob("*")):
        if "derivatives" in path.relative_to(root).parts:
            continue
        if path.is_file() and path.suffix.lower() in LOADER_REGISTRY:
            found.append(RecordingInfo(subject_id=_subject_id(path, root), recording_id=path.stem, path=path))
    return found


def load_recording(info: RecordingInfo, **loader_kwargs: Any) -> Recording:
    """Load ``info`` with the loader registered for its extension.

    Keyword arguments not accepted by that loader are ignored, so format-specific options
    (e.g. parquet ``layout``) can be passed unconditionally.
    """
    loader_cls = LOADER_REGISTRY.get(info.path.suffix.lower())
    if loader_cls is None:
        raise ValueError(f"No loader registered for '{info.path.suffix}'")
    accepted = {f.name for f in dataclasses.fields(loader_cls)} if dataclasses.is_dataclass(loader_cls) else set()
    return loader_cls(**{k: v for k, v in loader_kwargs.items() if k in accepted}).load(info)


def _decode_metadata(raw: dict[bytes, bytes] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in (raw or {}).items():
        key = k.decode(errors="replace")
        if key == "pandas":
            continue
        val = v.decode(errors="replace")
        try:
            out[key] = json.loads(val)
        except json.JSONDecodeError:
            out[key] = val
    return out


def write_parquet_recording(
    path: str | Path, data: np.ndarray, ch_names: list[str], sfreq: float, metadata: dict[str, Any] | None = None
) -> Path:
    """Write a (n_channels, n_samples) array as a wide parquet file with ``sfreq`` metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(pd.DataFrame(data.T.astype(np.float32), columns=ch_names), preserve_index=False)
    meta = dict(table.schema.metadata or {})
    for k, v in {"sfreq": sfreq, **(metadata or {})}.items():
        meta[str(k).encode()] = json.dumps(v).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)
    return path


def generate_synthetic_recording(
    path: str | Path,
    duration_sec: float = 120.0,
    sfreq: float = 512.0,
    shafts: dict[str, int] | None = None,
    n_spikes: int = 40,
    line_freq: float = 50.0,
    seed: int = 0,
) -> Path:
    """Create a synthetic sEEG-like parquet recording (pink noise + spikes + line noise) for local testing."""
    rng = np.random.default_rng(seed)
    shafts = shafts or {"A": 8, "B": 8, "C": 6}
    ch_names = [f"{s}{i}" for s, n in shafts.items() for i in range(1, n + 1)]
    n = int(duration_sec * sfreq)

    white = rng.standard_normal((len(ch_names), n))
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    pink = np.fft.irfft(np.fft.rfft(white, axis=1) / np.sqrt(np.maximum(freqs, 1.0)), n=n, axis=1)
    data = 40.0 * pink / pink.std(axis=1, keepdims=True)

    t = np.arange(n) / sfreq
    data += 5.0 * np.sin(2 * np.pi * line_freq * t)

    spike_t = np.arange(-0.1, 0.3, 1 / sfreq)
    spike = 250 * np.exp(-((spike_t / 0.012) ** 2)) - 80 * np.exp(-(((spike_t - 0.12) / 0.06) ** 2))
    for onset in rng.uniform(1, duration_sec - 1, n_spikes):
        center = rng.integers(len(ch_names))
        i0 = int(onset * sfreq)
        for ch in range(max(0, center - 2), min(len(ch_names), center + 3)):
            gain = 1.0 / (1 + abs(ch - center))
            data[ch, i0 : i0 + len(spike)] += gain * spike[: n - i0]

    return write_parquet_recording(path, data, ch_names, sfreq, {"units": "uV", "synthetic": True})
