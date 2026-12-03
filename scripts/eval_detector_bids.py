"""Benchmark the multi-sign IED candidate detector on the 25-subject BIDS dataset.

Compares:
  1. Per-channel detector only (no multi-channel factor, min_channels=1)
  2. Multi-channel soft factor (1-channel hits down-weighted, min_channels=1)
  3. Hard multi-channel filter (min_channels>=2 with multi-channel factor)

Run with:
    uv run python scripts/eval_detector_bids.py
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ied_detector.data_loader import discover_recordings, load_recording
from ied_detector.detector import DetectorConfig, rescore_candidates, scan_range
from ied_detector.displayer import BidsEventsDisplayer


def match_events(
    pred_peaks: np.ndarray,
    true_onsets: np.ndarray,
    tol_sec: float = 0.25,
) -> tuple[int, int, int]:
    """Greedy 1-to-1 nearest matching within ``tol_sec``. Returns ``(tp, fn, fp)``."""
    if len(true_onsets) == 0:
        return 0, 0, len(pred_peaks)
    if len(pred_peaks) == 0:
        return 0, len(true_onsets), 0

    pred_sorted = np.sort(pred_peaks)
    true_sorted = np.sort(true_onsets)
    used_pred = np.zeros(len(pred_sorted), dtype=bool)
    tp = 0
    for t in true_sorted:
        idx = int(np.searchsorted(pred_sorted, t))
        best_j = -1
        best_dist = tol_sec + 1.0
        for j in (idx - 1, idx, idx + 1):
            if 0 <= j < len(pred_sorted) and not used_pred[j]:
                d = abs(float(pred_sorted[j] - t))
                if d <= tol_sec and d < best_dist:
                    best_dist = d
                    best_j = j
        if best_j >= 0:
            used_pred[best_j] = True
            tp += 1
    fn = len(true_sorted) - tp
    fp = int((~used_pred).sum())
    return tp, fn, fp


def evaluate_mode(
    per_subject: list[dict],
    base_cfg: DetectorConfig,
    *,
    use_mc_factor: bool,
    min_channels: int,
    thresholds: list[float],
    tol_sec: float = 0.25,
) -> pd.DataFrame:
    total_dur_min = sum(s["duration_sec"] for s in per_subject) / 60.0
    rows = []
    for thr in thresholds:
        cfg = dataclasses.replace(
            base_cfg,
            use_multichannel_factor=use_mc_factor,
            min_channels=min_channels,
            confidence_threshold=thr,
        )
        tot_tp = tot_fn = tot_fp = 0
        subj_recalls = []
        for s in per_subject:
            scored = rescore_candidates(s["raw_df"], cfg, apply_filters=True)
            peaks = scored["peak_sec"].to_numpy(dtype=np.float64) if not scored.empty else np.array([], dtype=np.float64)
            tp, fn, fp = match_events(peaks, s["true_times"], tol_sec=tol_sec)
            tot_tp += tp
            tot_fn += fn
            tot_fp += fp
            if len(s["true_times"]) > 0:
                subj_recalls.append(tp / len(s["true_times"]))
        recall = tot_tp / max(tot_tp + tot_fn, 1)
        prec = tot_tp / max(tot_tp + tot_fp, 1)
        f1 = 2 * prec * recall / max(prec + recall, 1e-9)
        tp_per_min = tot_tp / max(total_dur_min, 1e-6)
        fp_per_min = tot_fp / max(total_dur_min, 1e-6)
        tp_fp_ratio = tot_tp / max(tot_fp, 1)
        fp_tp_ratio = tot_fp / max(tot_tp, 1)
        rows.append(
            {
                "threshold": thr,
                "recall": recall,
                "mean_subj_recall": float(np.mean(subj_recalls)),
                "TP": tot_tp,
                "FN": tot_fn,
                "FP": tot_fp,
                "precision": prec,
                "F1": f1,
                "TP_per_min": tp_per_min,
                "FP_per_min": fp_per_min,
                "TP_to_FP": tp_fp_ratio,
                "FP_to_TP": fp_tp_ratio,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    bids_dir = Path("data/public_bids")
    recs = discover_recordings(bids_dir)
    if not recs:
        raise SystemExit(f"No recordings found under {bids_dir}")

    base_cfg = DetectorConfig(floor_score=0.20)
    bids_disp = BidsEventsDisplayer(window_sec=0.3)

    per_subject: list[dict] = []
    gt_ch_counts: list[int] = []
    t_start = time.perf_counter()

    for info in recs:
        rec = load_recording(info)
        gt = bids_disp.get_candidates(rec)
        # Recover exact expert mark center from window
        true_times = (gt["onset_sec"] + gt["duration_sec"] / 2.0).to_numpy(dtype=np.float64) if not gt.empty else np.array([])
        for chs in gt["channels"]:
            gt_ch_counts.append(len(chs))

        raw_df = scan_range(rec, cfg=base_cfg)
        per_subject.append(
            {
                "subject_id": rec.subject_id,
                "duration_sec": rec.duration_sec,
                "n_ch": len(rec.ch_names),
                "true_times": true_times,
                "gt_channels": list(gt["channels"]),
                "raw_df": raw_df,
            }
        )

    elapsed = time.perf_counter() - t_start
    total_gt = sum(len(s["true_times"]) for s in per_subject)
    total_min = sum(s["duration_sec"] for s in per_subject) / 60.0
    print(f"Scanned {len(per_subject)} BIDS subjects ({total_min:.1f} min, {total_gt} expert IEDs) in {elapsed:.1f} s\n")

    # 1. Ground-truth channel count distribution from expert interpretation TSVs
    gt_s = pd.Series(gt_ch_counts)
    print("=== Ground-Truth Expert Channel Counts (from derivatives/*_events_interpretation.tsv) ===")
    n_with_chs = int((gt_s > 0).sum())
    n_1ch = int((gt_s == 1).sum())
    n_2plus = int((gt_s >= 2).sum())
    n_3plus = int((gt_s >= 3).sum())
    print(
        f"  Total events: {len(gt_s)} | With channel info: {n_with_chs} | "
        f"1 ch: {n_1ch} ({100*n_1ch/max(n_with_chs,1):.1f}%) | "
        f">=2 ch: {n_2plus} ({100*n_2plus/max(n_with_chs,1):.1f}%) | "
        f">=3 ch: {n_3plus} ({100*n_3plus/max(n_with_chs,1):.1f}%)\n"
    )

    thresholds = [0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    for tol in (0.25, 0.50):
        print(f"================ MATCH TOLERANCE = +/-{tol:.2f} s ================")
        for label, use_mc, min_ch in [
            ("Mode 1: Per-Channel ONLY (no MC factor, min_ch=1)", False, 1),
            ("Mode 2: Soft Multi-Channel Factor (min_ch=1, 1ch x0.5)", True, 1),
            ("Mode 3: Hard Multi-Channel Filter (MC factor, min_ch>=2)", True, 2),
        ]:
            print(f"\n--- {label} ---")
            df = evaluate_mode(
                per_subject,
                base_cfg,
                use_mc_factor=use_mc,
                min_channels=min_ch,
                thresholds=thresholds,
                tol_sec=tol,
            )
            print(
                df.to_string(
                    index=False,
                    formatters={
                        "threshold": "{:.2f}".format,
                        "recall": "{:.3f}".format,
                        "mean_subj_recall": "{:.3f}".format,
                        "precision": "{:.3f}".format,
                        "F1": "{:.3f}".format,
                        "TP_per_min": "{:.1f}".format,
                        "FP_per_min": "{:.1f}".format,
                        "TP_to_FP": "{:.2f}".format,
                        "FP_to_TP": "{:.2f}".format,
                    },
                )
            )

    # Per-subject breakdown at high-recall operating point for Mode 1 vs Mode 3
    print("\n=== Per-Subject Recall Breakdown (+/-0.25s, threshold=0.55) ===")
    rows = []
    cfg_m1 = dataclasses.replace(base_cfg, use_multichannel_factor=False, min_channels=1, confidence_threshold=0.55)
    cfg_m3 = dataclasses.replace(base_cfg, use_multichannel_factor=True, min_channels=2, confidence_threshold=0.55)
    for s in per_subject:
        p1 = rescore_candidates(s["raw_df"], cfg_m1, apply_filters=True)["peak_sec"].to_numpy(dtype=np.float64)
        p3 = rescore_candidates(s["raw_df"], cfg_m3, apply_filters=True)["peak_sec"].to_numpy(dtype=np.float64)
        tp1, fn1, fp1 = match_events(p1, s["true_times"], tol_sec=0.25)
        tp3, fn3, fp3 = match_events(p3, s["true_times"], tol_sec=0.25)
        n_gt = len(s["true_times"])
        dur_m = s["duration_sec"] / 60.0
        rows.append(
            {
                "subj": s["subject_id"],
                "n_ch": s["n_ch"],
                "GT": n_gt,
                "M1_rec": tp1 / max(n_gt, 1),
                "M1_FP/m": fp1 / dur_m,
                "M3_rec": tp3 / max(n_gt, 1),
                "M3_FP/m": fp3 / dur_m,
            }
        )
    print(
        pd.DataFrame(rows).to_string(
            index=False,
            formatters={"M1_rec": "{:.2f}".format, "M1_FP/m": "{:.1f}".format, "M3_rec": "{:.2f}".format, "M3_FP/m": "{:.1f}".format},
        )
    )


if __name__ == "__main__":
    main()
