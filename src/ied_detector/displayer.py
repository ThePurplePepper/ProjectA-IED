"""Candidate-event providers for the annotation GUI.

Any detector (e.g. the future majority-vote detector) only needs to subclass
``BaseEventDisplayer`` and return a DataFrame with ``CANDIDATE_COLUMNS``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ied_detector.data_loader import Recording
from ied_detector.detector import DetectorConfig, rescore_candidates, scan_range

CANDIDATE_COLUMNS = ["event_id", "subject_id", "onset_sec", "duration_sec", "channels", "confidence_score"]
OPTIONAL_CANDIDATE_COLUMNS = ["description"]


class BaseEventDisplayer(ABC):
    """Produces candidate events to be reviewed by a human annotator."""

    name: str = "base"

    @abstractmethod
    def get_candidates(self, recording: Recording) -> pd.DataFrame:
        """Return candidates sorted by onset with columns ``CANDIDATE_COLUMNS`` (+ optional ``description``).

        ``channels`` holds a list of channel names per event; ``onset_sec`` is relative to recording start.
        """

    @staticmethod
    def _finalize(rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=CANDIDATE_COLUMNS + OPTIONAL_CANDIDATE_COLUMNS)
        df["description"] = df["description"].fillna("")
        return df.sort_values("onset_sec", kind="stable").reset_index(drop=True)


@dataclass
class DummyDisplayer(BaseEventDisplayer):
    """Random candidate windows; placeholder until a real detector is plugged in.

    Each event is drawn from its own RNG stream seeded by ``(seed, index)`` so event IDs and
    positions are stable across sessions and when ``n_candidates`` changes.
    """

    n_candidates: int = 20
    window_sec: float = 0.3
    seed: int = 0
    max_channels_per_event: int = 3
    name: str = "dummy"

    def get_candidates(self, recording: Recording) -> pd.DataFrame:
        n_ch = len(recording.ch_names)
        latest_onset = max(recording.duration_sec - self.window_sec, 0.0)
        rows = []
        for i in range(self.n_candidates):
            rng = np.random.default_rng([self.seed, i])
            first = int(rng.integers(n_ch))
            n_sel = int(rng.integers(1, min(self.max_channels_per_event, n_ch) + 1))
            rows.append(
                {
                    "event_id": f"{recording.recording_id}-{self.name}-s{self.seed}-{i:04d}",
                    "subject_id": recording.subject_id,
                    "onset_sec": round(float(rng.uniform(0.0, latest_onset)), 4),
                    "duration_sec": float(self.window_sec),
                    "channels": recording.ch_names[first : first + n_sel],
                    "confidence_score": round(float(rng.uniform()), 3),
                }
            )
        return self._finalize(rows)


def _bids_root(path: Path) -> Path | None:
    for parent in path.parents:
        if (parent / "dataset_description.json").exists():
            return parent
    return None


@dataclass
class BidsEventsDisplayer(BaseEventDisplayer):
    """Expert-marked events from a BIDS dataset, for review / relabelling.

    Onsets come from ``<rec>_events.tsv`` next to the ``*_ieeg.<ext>`` file. Channels are taken from the
    nearest row (within ``match_tol_sec``) of ``derivatives/<rec>_events_interpretation.tsv`` when it exists.
    Expert marks are points in time, so each candidate is a ``window_sec`` window centred on the mark.
    """

    window_sec: float = 0.3
    match_tol_sec: float = 0.5
    name: str = "expert"

    @staticmethod
    def events_path(recording_path: Path) -> Path:
        stem = recording_path.stem.removesuffix("_ieeg")
        return recording_path.with_name(f"{stem}_events.tsv")

    @classmethod
    def is_available(cls, recording_path: Path) -> bool:
        return cls.events_path(recording_path).exists()

    def _interpretation(self, recording_path: Path) -> pd.DataFrame | None:
        root = _bids_root(recording_path)
        stem = recording_path.stem.removesuffix("_ieeg")
        path = root / "derivatives" / f"{stem}_events_interpretation.tsv" if root else None
        if path is None or not path.exists():
            return None
        df = pd.read_csv(path, sep="\t")
        return df if {"time_in_sec", "chans"} <= set(df.columns) else None

    def get_candidates(self, recording: Recording) -> pd.DataFrame:
        path = self.events_path(recording.info.path)
        if not path.exists():
            return self._finalize([])
        events = pd.read_csv(path, sep="\t")
        interp = self._interpretation(recording.info.path)
        known = set(recording.ch_names)
        rows = []
        for i, ev in events.iterrows():
            onset = float(ev["onset"])
            channels: list[str] = []
            if interp is not None and len(interp):
                j = (interp["time_in_sec"] - onset).abs().idxmin()
                if abs(interp.at[j, "time_in_sec"] - onset) <= self.match_tol_sec:
                    channels = [c for c in str(interp.at[j, "chans"]).split() if c in known]
            start = min(max(onset - self.window_sec / 2, 0.0), max(recording.duration_sec - self.window_sec, 0.0))
            rows.append(
                {
                    "event_id": f"{recording.recording_id}-{self.name}-{i:04d}",
                    "subject_id": recording.subject_id,
                    "onset_sec": round(start, 4),
                    "duration_sec": float(self.window_sec),
                    "channels": channels,
                    "confidence_score": 1.0,
                    "description": str(ev.get("trial_type", "")),
                }
            )
        return self._finalize(rows)


@dataclass
class SuspectedIEDDisplayer(BaseEventDisplayer):
    """Multi-sign & multi-channel high-recall IED candidate detector."""

    config: DetectorConfig = field(default_factory=DetectorConfig)
    tmin: float = 0.0
    tmax: float | None = None
    channels: list[str] | None = None
    name: str = "msdet"

    def get_candidates(self, recording: Recording) -> pd.DataFrame:
        raw = scan_range(recording, tmin=self.tmin, tmax=self.tmax, cfg=self.config, channels=self.channels)
        return rescore_candidates(raw, self.config, apply_filters=True)


@dataclass
class FalachLGBMDisplayer(BaseEventDisplayer):
    """Falach et al. (2024) 14-feature LightGBM candidate detector (1:1 or unbalanced regularized)."""

    variant: str = "falach_unbal_reg"
    threshold: float = 0.10
    window_sec: float = 0.2
    tmin: float = 0.0
    tmax: float | None = None
    cache_dir: Path = field(default_factory=lambda: Path(".cache"))
    name: str = "falach_lgbm"

    def get_candidates(self, recording: Recording) -> pd.DataFrame:
        from ied_detector.falach_lgbm import (
            FALACH_VARIANT_1TO1,
            falach_epochs_to_candidates,
            get_or_train_falach_booster,
            score_falach_chunk,
        )

        booster, _ = get_or_train_falach_booster(
            self.variant, cache_dir=self.cache_dir, exclude_subject=recording.subject_id
        )
        end = recording.duration_sec if self.tmax is None else min(self.tmax, recording.duration_sec)
        bids_cache = self.cache_dir / "falach_bids_all_monopolar.parquet"
        ep_df = score_falach_chunk(recording, self.tmin, end, booster, bids_cache_path=bids_cache)
        label = "Falach 1:1 LGBM" if self.variant == FALACH_VARIANT_1TO1 else "Falach Unbal-Reg LGBM"
        return falach_epochs_to_candidates(
            ep_df,
            recording_id=recording.recording_id,
            subject_id=recording.subject_id,
            threshold=self.threshold,
            window_sec=self.window_sec,
            duration_limit_sec=recording.duration_sec,
            variant_label=label,
            id_prefix=self.variant,
        )
