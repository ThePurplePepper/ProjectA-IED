"""Shared continuous-recording post-processing and event-level evaluation.

The same rules apply to every trained model and to the rule-based detector:

1. **Events.** A trained model scores every window of a continuous recording (including windows whose
   training label is unknown). Windows with probability >= threshold that overlap or are at most
   ``merge_gap_sec`` apart merge into one predicted event, placed at the probability-weighted mean of
   their centres. The detector's events are its candidate peaks above its confidence threshold.
2. **Scope.** Only reviewed time counts: predicted events and expert marks outside the recording's
   reviewed intervals are discarded, and false positives are normalised by reviewed hours.
3. **Matching.** One-to-one, closest pairs first, within ``tolerance_sec``.
4. **Metrics.** Sensitivity, precision, F1 and false positives per hour, pooled over recordings.
5. **Thresholds** are selected on validation (max F1, ties -> higher threshold) and then fixed for test.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ied_detector.training.data import DataConfig, PreparedRecording, slice_padded_window


@dataclass
class EvalRecording:
    key: str
    subject_id: str
    duration_sec: float
    reviewed: list[tuple[float, float]]
    true_onsets: np.ndarray
    events_at: Callable[[float], np.ndarray]  # threshold -> predicted event times (s)


def windows_to_events(starts: np.ndarray, probs: np.ndarray, window_sec: float, threshold: float,
                      merge_gap_sec: float = 0.0) -> np.ndarray:
    starts, probs = np.asarray(starts, np.float64), np.asarray(probs, np.float64)
    order = np.argsort(starts)
    starts, probs = starts[order], probs[order]
    hit = np.flatnonzero(probs >= threshold)
    if not len(hit):
        return np.empty(0)
    events, run = [], [hit[0]]
    for i in hit[1:]:
        if starts[i] - (starts[run[-1]] + window_sec) <= merge_gap_sec:
            run.append(i)
        else:
            events.append(run)
            run = [i]
    events.append(run)
    centres = starts + window_sec / 2
    return np.array([np.average(centres[r], weights=probs[r]) for r in events])


def candidates_to_events(centers: np.ndarray, probs: np.ndarray, threshold: float,
                         merge_gap_sec: float = 0.0) -> np.ndarray:
    """Filter Stage-1 candidate peak centers by Stage-2 probability, optionally merging close peaks."""
    centers, probs = np.asarray(centers, np.float64), np.asarray(probs, np.float64)
    order = np.argsort(centers)
    centers, probs = centers[order], probs[order]
    hit = np.flatnonzero(probs >= threshold)
    if not len(hit):
        return np.empty(0)
    if merge_gap_sec <= 0.0:
        return centers[hit]
    events, run = [], [hit[0]]
    for i in hit[1:]:
        if centers[i] - centers[run[-1]] <= merge_gap_sec:
            run.append(i)
        else:
            events.append(run)
            run = [i]
    events.append(run)
    return np.array([np.average(centers[r], weights=probs[r]) for r in events])


def in_intervals(times: np.ndarray, intervals: Iterable[tuple[float, float]]) -> np.ndarray:
    times = np.asarray(times, np.float64)
    keep = np.zeros(len(times), bool)
    for lo, hi in intervals:
        keep |= (times >= lo) & (times <= hi)
    return keep


def match_events(pred: np.ndarray, true: np.ndarray, tolerance_sec: float) -> tuple[int, int, int]:
    """One-to-one matching within ``tolerance_sec``, closest pairs first. Returns ``(tp, fn, fp)``."""
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    if not len(pred) or not len(true):
        return 0, len(true), len(pred)
    dist = np.abs(pred[:, None] - true[None, :])
    p_idx, t_idx = np.nonzero(dist <= tolerance_sec)
    used_p, used_t = set(), set()
    for k in np.argsort(dist[p_idx, t_idx], kind="stable"):
        p, t = int(p_idx[k]), int(t_idx[k])
        if p not in used_p and t not in used_t:
            used_p.add(p)
            used_t.add(t)
    tp = len(used_p)
    return tp, len(true) - tp, len(pred) - tp


def reviewed_hours(rec: EvalRecording) -> float:
    return sum(max(min(hi, rec.duration_sec) - max(lo, 0.0), 0.0) for lo, hi in rec.reviewed) / 3600


def evaluate(recordings: Sequence[EvalRecording], threshold: float, tolerance_sec: float) -> dict[str, float]:
    tp = fn = fp = 0
    for rec in recordings:
        if not rec.reviewed:
            continue
        pred = rec.events_at(threshold)
        t, f_n, f_p = match_events(pred[in_intervals(pred, rec.reviewed)],
                                   rec.true_onsets[in_intervals(rec.true_onsets, rec.reviewed)], tolerance_sec)
        tp, fn, fp = tp + t, fn + f_n, fp + f_p
    hours = sum(reviewed_hours(r) for r in recordings)
    sens = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    return {"threshold": float(threshold), "tp": tp, "fn": fn, "fp": fp, "sensitivity": sens, "precision": prec,
            "f1": 2 * sens * prec / max(sens + prec, 1e-12), "fp_per_hour": fp / hours if hours else float("nan")}


def sweep(recordings: Sequence[EvalRecording], thresholds: Iterable[float], tolerance_sec: float) -> pd.DataFrame:
    return pd.DataFrame([evaluate(recordings, t, tolerance_sec) for t in thresholds])


def select_threshold(table: pd.DataFrame) -> float:
    best = table.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
    return float(best["threshold"])


def coverage_report(recordings: Sequence[EvalRecording]) -> dict[str, float | int]:
    """Scope and completeness of the annotations used for evaluation."""
    marks = sum(len(r.true_onsets) for r in recordings)
    in_review = sum(int(in_intervals(r.true_onsets, r.reviewed).sum()) for r in recordings)
    return {
        "recordings": len(recordings),
        "recordings_without_review": sum(not r.reviewed for r in recordings),
        "recorded_hours": sum(r.duration_sec for r in recordings) / 3600,
        "reviewed_hours": sum(reviewed_hours(r) for r in recordings),
        "expert_marks": marks,
        "expert_marks_in_reviewed_time": in_review,
    }


@torch.no_grad()
def predict_recording(model: torch.nn.Module, rec: PreparedRecording, cfg: DataConfig,
                      scale: tuple[float, float] = (0.0, 1.0), batch_size: int = 256) -> np.ndarray:
    """Window probabilities for every start in ``rec.starts`` (all channels, no padding)."""
    model.eval()
    device = next(model.parameters()).device
    n = cfg.window_samples
    pad = cfg.context_pad_samples
    mean, std = scale
    neighbors = torch.from_numpy(rec.layout.neighbors).to(device)
    out = []
    for i in range(0, len(rec.starts), batch_size):
        idx = [int(round(s * cfg.sfreq)) for s in rec.starts[i:i + batch_size]]
        x = torch.from_numpy(np.stack([
            (slice_padded_window(rec.data, j, n, pad) - mean) / std for j in idx
        ]).astype(np.float32))
        b, c = x.shape[:2]
        mask = torch.ones(b, c, dtype=torch.bool, device=device)
        logits = model(x.to(device), mask, neighbors.expand(b, c, 2))
        out.append(torch.sigmoid(logits.reshape(-1)).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def model_eval_recordings(model: torch.nn.Module, recordings: Sequence[PreparedRecording], cfg: DataConfig,
                          scale: tuple[float, float] = (0.0, 1.0), merge_gap_sec: float = 0.0) -> list[EvalRecording]:
    out = []
    for rec in recordings:
        probs = predict_recording(model, rec, cfg, scale)
        if cfg.sampling_mode == "v4_candidates":
            centers = np.asarray(rec.starts, np.float64) + cfg.window_sec / 2.0
            fn = lambda thr, c=centers, p=probs: candidates_to_events(c, p, thr, merge_gap_sec)
        else:
            fn = lambda thr, s=rec.starts, p=probs: windows_to_events(s, p, cfg.window_sec, thr, merge_gap_sec)
        out.append(EvalRecording(
            rec.key, rec.subject_id, rec.data.shape[1] / cfg.sfreq, list(rec.annotations.reviewed),
            np.asarray(rec.annotations.onsets, np.float64), fn))
    return out
