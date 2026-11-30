"""Persistent storage of human IED annotations.

One TSV per recording at ``<root>/<subject_id>/<recording_id>_annotations.tsv``; rows are
unique per ``(event_id, reviewer)``. Every write goes to a temp file followed by an atomic
``os.replace`` so a crash never leaves a half-written file.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

LABELS = ("IED", "Non-IED", "Uncertain")
ANNOTATION_COLUMNS = [
    "event_id",
    "subject_id",
    "onset_sec",
    "duration_sec",
    "channels",
    "label",
    "reviewer",
    "notes",
    "timestamp",
]
DEFAULT_ANNOTATION_DIR = Path("outputs/annotations")
_CHANNEL_SEP = ","


def _safe(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", str(name)) or "_"


class AnnotationStore:
    """Load / upsert annotations for a single recording."""

    def __init__(self, subject_id: str, recording_id: str, root: str | Path = DEFAULT_ANNOTATION_DIR):
        self.path = Path(root) / _safe(subject_id) / f"{_safe(recording_id)}_annotations.tsv"
        self._df = self._read()

    def _read(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=ANNOTATION_COLUMNS)
        df = pd.read_csv(self.path, sep="\t", dtype={"event_id": str, "reviewer": str}, keep_default_na=False)
        return df.reindex(columns=ANNOTATION_COLUMNS)

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".tmp_", suffix=".tsv")
        try:
            with os.fdopen(fd, "w", newline="") as f:
                self._df.to_csv(f, sep="\t", index=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @property
    def df(self) -> pd.DataFrame:
        return self._df.copy()

    def for_reviewer(self, reviewer: str) -> pd.DataFrame:
        return self._df[self._df["reviewer"] == reviewer].copy()

    def get(self, event_id: str, reviewer: str) -> dict | None:
        rows = self._df[(self._df["event_id"] == event_id) & (self._df["reviewer"] == reviewer)]
        return rows.iloc[-1].to_dict() if len(rows) else None

    def annotate(
        self,
        event_id: str,
        subject_id: str,
        onset_sec: float,
        duration_sec: float,
        channels: Iterable[str] | str,
        label: str,
        reviewer: str,
        notes: str = "",
    ) -> dict:
        """Insert or replace the annotation for ``(event_id, reviewer)`` and persist immediately."""
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, got {label!r}")
        if not reviewer:
            raise ValueError("reviewer must be a non-empty string")
        row = {
            "event_id": str(event_id),
            "subject_id": str(subject_id),
            "onset_sec": float(onset_sec),
            "duration_sec": float(duration_sec),
            "channels": channels if isinstance(channels, str) else _CHANNEL_SEP.join(channels),
            "label": label,
            "reviewer": reviewer,
            "notes": (notes or "").replace("\t", " ").replace("\n", " ").strip(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        keep = ~((self._df["event_id"] == row["event_id"]) & (self._df["reviewer"] == reviewer))
        new = pd.DataFrame([row], columns=ANNOTATION_COLUMNS)
        self._df = new if not keep.any() else pd.concat([self._df[keep], new], ignore_index=True)
        self._write()
        return row

    def remove(self, event_id: str, reviewer: str) -> bool:
        """Delete the annotation for ``(event_id, reviewer)``; returns whether anything was removed."""
        mask = (self._df["event_id"] == event_id) & (self._df["reviewer"] == reviewer)
        if not mask.any():
            return False
        self._df = self._df[~mask].reset_index(drop=True)
        self._write()
        return True
