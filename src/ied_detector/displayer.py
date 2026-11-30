"""Candidate-event providers for the annotation GUI.

Any detector (e.g. the future majority-vote detector) only needs to subclass
``BaseEventDisplayer`` and return a DataFrame with ``CANDIDATE_COLUMNS``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ied_detector.data_loader import Recording

CANDIDATE_COLUMNS = ["event_id", "subject_id", "onset_sec", "duration_sec", "channels", "confidence_score"]


class BaseEventDisplayer(ABC):
    """Produces candidate events to be reviewed by a human annotator."""

    name: str = "base"

    @abstractmethod
    def get_candidates(self, recording: Recording) -> pd.DataFrame:
        """Return candidates sorted by onset with columns ``CANDIDATE_COLUMNS``.

        ``channels`` holds a list of channel names per event; ``onset_sec`` is relative to recording start.
        """

    @staticmethod
    def _finalize(rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)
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
