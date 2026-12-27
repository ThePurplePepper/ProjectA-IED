"""Benchmark ML meta-scorers on top of v4 Stage-1A candidate peaks.

Compares hand-tuned v4 against:
  - Tier 1: L2-regularized Logistic Regression on domain-invariant peak features
  - Tier 2A: Monotone-constrained shallow LightGBM (enforces neurophysiological directions)
  - Tier 2B: Shallow regularized LightGBM (unconstrained)

Evaluated strictly on continuous recordings (+/-0.25 s greedy 1-to-1 matching) under:
  A. 25-fold Leave-One-Subject-Out (LOSO) across all 25 BIDS subjects
  B. Cross-Hospital (UCLA 16 <-> TASMC 9)
  C. Cross-Annotator / Small-to-Large-Array (MTL sub-01..15 -> Full-montage sub-16..25)
  D. Rambam Patient3 (first 120 s, 86 ch) sanity check (candidate rates & top detections)

Run with:
    .venv/Scripts/python.exe scripts/benchmark_v4_ml.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import ndimage, signal, stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_detector_bids import match_events  # noqa: E402

from ied_detector.data_loader import Recording, RecordingInfo, discover_recordings, load_recording  # noqa: E402
from ied_detector.detector import (  # noqa: E402
    DetectorConfig,
    _combine_signs,
    _compute_sign_maps,
    _extract_peak_features,
    _get_locality_matrix,
    _preprocess_chunk,
    _ricker_wavelet,
    _robust_block_scale,
    deduplicate_candidates,
    rescore_candidates,
)
from ied_detector.displayer import BidsEventsDisplayer  # noqa: E402
from ied_detector.signal_utils import bandpass, shaft_of  # noqa: E402

CACHE_DIR = Path(".cache")
BIDS_CACHE = CACHE_DIR / "bids_v4_ml_features.parquet"
RAMBAM_CACHE = CACHE_DIR / "rambam_p3_v4_ml_features.parquet"

# Domain-invariant features ONLY (no raw uV amplitudes, no channel names, no whole-recording channel stats)
FEATURE_COLS: list[str] = [
    # Un-collapsed energy Z-scores (primary + locally-weighted best neighbor)
    "z_wav_35",
    "z_wav_75",
    "z_wav_140",
    "z_wav_loc2",
    "z_spike_log",
    "z_spike_log_loc2",
    "z_tkeo",
    "z_tkeo_loc2",
    "z_ptp",
    "z_slope",
    "z_broadband",
    # Un-collapsed morphology / anti-spindle / clinical IED features
    "flank_iso_hf",
    "flank_iso_bb",
    "n_osc",
    "kurt_hf",
    "kurt_bb",
    "spec_ent",
    "hjorth_mob",
    "hjorth_comp",
    "half_width_ms",
    "slow_wave_after",
    "sharpness_ratio",
    # Spatial-locality features
    "s1_score",
    "s2_local_raw",
    "s_local_top2",
    "s_same_shaft",
    "local_prominence",
    "focal_ratio",
    "n_local_channels",
    "log_n_valid",
]

# Monotonicity constraints for Tier 2A (+1 = higher implies more IED-like, -1 = less, 0 = flexible)
MONOTONE_MAP: dict[str, int] = {
    "z_wav_35": 1,
    "z_wav_75": 1,
    "z_wav_140": 1,
    "z_wav_loc2": 1,
    "z_spike_log": 1,
    "z_spike_log_loc2": 1,
    "z_tkeo": 1,
    "z_tkeo_loc2": 1,
    "z_ptp": 1,
    "z_slope": 1,
    "z_broadband": 1,
    "flank_iso_hf": 1,
    "flank_iso_bb": 1,
    "n_osc": -1,
    "kurt_hf": 1,
    "kurt_bb": 1,
    "spec_ent": 1,
    "hjorth_mob": 0,
    "hjorth_comp": 0,
    "half_width_ms": 0,  # spikes sit in sweet spot 20-120ms (non-monotonic vs <10ms glitch or >250ms slow wave)
    "slow_wave_after": 1,
    "sharpness_ratio": 0,
    "s1_score": 1,
    "s2_local_raw": 1,
    "s_local_top2": 1,
    "s_same_shaft": 1,
    "local_prominence": 1,
    "focal_ratio": 1,
    "n_local_channels": 1,
    "log_n_valid": -1,
}


def _hjorth(seg: np.ndarray) -> tuple[float, float]:
    """Scale-invariant Hjorth mobility & complexity on a 1D epoch."""
    if len(seg) < 8:
        return 0.0, 0.0
    v0 = float(np.var(seg))
    if v0 <= 1e-12:
        return 0.0, 0.0
    d1 = np.diff(seg)
    v1 = float(np.var(d1))
    if v1 <= 1e-12:
        return 0.0, 0.0
    d2 = np.diff(d1)
    v2 = float(np.var(d2))
    mob = float(np.sqrt(v1 / v0))
    comp = float(np.sqrt(v2 / v1) / max(mob, 1e-9)) if v2 > 0 else 0.0
    return mob, comp


def _half_width_ms(seg_mid: np.ndarray, center_offset: int, fs: float) -> float:
    """Full-width at half-maximum (ms) of the main spike deflection around center_offset."""
    if len(seg_mid) < 5:
        return 100.0
    a = np.abs(seg_mid)
    # Find peak near center
    win = max(int(round(0.05 * fs)), 2)
    lo = max(0, center_offset - win)
    hi = min(len(a), center_offset + win + 1)
    pk = lo + int(np.argmax(a[lo:hi]))
    half_val = 0.5 * float(a[pk])
    if half_val <= 1e-9:
        return 100.0
    left = pk
    while left > 0 and a[left] >= half_val:
        left -= 1
    right = pk
    while right < len(a) - 1 and a[right] >= half_val:
        right += 1
    return float((right - left) * 1000.0 / fs)


def extract_recording_peaks(
    rec: Recording,
    cfg: DetectorConfig,
    tmax_limit: float | None = None,
) -> pd.DataFrame:
    """Run v4 Stage-1A peak proposal and extract all domain-invariant features + v4 baseline score."""
    cont_signs = ("wavelet", "tkeo", "amp_slope", "broadband")
    dur = float(rec.duration_sec) if tmax_limit is None else min(float(rec.duration_sec), float(tmax_limit))
    rows: list[dict] = []
    cursor = 0.0

    while cursor < dur:
        nxt = min(cursor + cfg.chunk_sec, dur)
        pad_lo = max(0.0, cursor - cfg.margin_sec)
        pad_hi = min(float(rec.duration_sec), nxt + cfg.margin_sec)
        _, raw, ch_names = rec.get_window(pad_lo, pad_hi)
        if raw.size == 0 or raw.shape[1] < 16:
            cursor = nxt
            continue

        x, names, fs, valid = _preprocess_chunk(raw, ch_names, rec.sfreq, cfg, rec.line_freq)
        n_valid = int(valid.sum())
        if n_valid == 0 or x.shape[1] < 16:
            cursor = nxt
            continue

        vidx = np.flatnonzero(valid)
        xv = x[vidx]
        vnames = [names[i] for i in vidx]
        n_samp = xv.shape[1]
        shafts = [shaft_of(c) for c in vnames]
        loc_w = _get_locality_matrix(rec, vnames, cfg)

        # Standard v4 sign maps & combined map (so Stage-1A peaks are 100% identical to v4!)
        sign_maps, x_hf, iso_map = _compute_sign_maps(xv, fs, cfg)
        combined = _combine_signs(sign_maps, cont_signs, cfg.sign_weights())

        i_start = int(round((cursor - pad_lo) * fs))
        i_stop = min(int(round((nxt - pad_lo) * fs)), n_samp)
        if i_stop <= i_start:
            cursor = nxt
            continue

        max_env = combined.max(axis=0)
        min_dist = max(int(round(cfg.merge_window_sec * fs)), 1)
        peaks, _ = signal.find_peaks(max_env, height=cfg.floor_score, distance=min_dist)
        peaks = peaks[(peaks >= i_start) & (peaks < i_stop)]
        if len(peaks) == 0:
            cursor = nxt
            continue

        # Additional un-collapsed Z-score maps (reusing xv, x_hf)
        z_wav_scales: list[np.ndarray] = []
        for width_sec in cfg.wavelet_widths_sec:
            a = max(width_sec * fs / 2.4, 1.2)
            half = max(int(round(3.5 * a)), 4)
            w = _ricker_wavelet(2 * half + 1, a)
            s_resp = signal.oaconvolve(xv, w[None, :], mode="same", axes=-1)
            cw, sc = _robust_block_scale(s_resp, fs)
            z_wav_scales.append((np.abs(s_resp - cw) / sc).astype(np.float32))

        x_mid = bandpass(xv, fs, l_freq=cfg.spike_band_low, h_freq=min(cfg.spike_band_high, 0.45 * fs), order=4)
        mid_env = ndimage.maximum_filter1d(np.abs(x_mid), size=max(int(round(0.06 * fs)), 3), axis=-1, mode="nearest")
        log_mid = np.log(mid_env + 1e-6)
        c_lm, s_lm = _robust_block_scale(log_mid, fs)
        z_spike_log_map = ((log_mid - c_lm) / s_lm).astype(np.float32)

        x_tk = bandpass(xv, fs, l_freq=cfg.tkeo_band_low, h_freq=min(cfg.tkeo_band_high, 0.45 * fs), order=4)
        tkeo = np.zeros_like(x_tk)
        tkeo[:, 1:-1] = np.abs(x_tk[:, 1:-1] ** 2 - x_tk[:, :-2] * x_tk[:, 2:])
        tkeo_env = np.sqrt(np.maximum(ndimage.uniform_filter1d(tkeo, size=max(int(round(0.035 * fs)), 3), axis=-1, mode="nearest"), 0.0))
        log_tk = np.log(tkeo_env + 1e-6)
        c_tk, s_tk = _robust_block_scale(log_tk, fs)
        z_tkeo_map = ((log_tk - c_tk) / s_tk).astype(np.float32)

        ptp = ndimage.maximum_filter1d(xv, size=max(int(round(0.12 * fs)), 3), axis=-1, mode="nearest") - ndimage.minimum_filter1d(
            xv, size=max(int(round(0.12 * fs)), 3), axis=-1, mode="nearest"
        )
        c_ptp, s_ptp = _robust_block_scale(ptp, fs)
        z_ptp_map = np.maximum((ptp - c_ptp) / s_ptp, 0.0).astype(np.float32)

        dx = np.abs(np.diff(xv, axis=-1, prepend=xv[:, :1]))
        slope = ndimage.maximum_filter1d(dx, size=max(int(round(0.04 * fs)), 3), axis=-1, mode="nearest")
        c_sl, s_sl = _robust_block_scale(slope, fs)
        z_slope_map = np.maximum((slope - c_sl) / s_sl, 0.0).astype(np.float32)

        # Broadband 1-70 Hz envelope & slow-wave 1-4 Hz band for clinical morphology features
        bb_abs = np.abs(xv)
        bb_c = ndimage.uniform_filter1d(bb_abs, size=max(int(round(0.10 * fs)), 3), axis=-1, mode="nearest")
        bb_f = ndimage.uniform_filter1d(bb_abs, size=max(int(round(0.80 * fs)), 9), axis=-1, mode="nearest")
        iso_bb_map = (bb_c / np.maximum(bb_f, 1e-6)).astype(np.float32)

        x_slow = bandpass(xv, fs, l_freq=1.0, h_freq=4.0, order=3)
        c_sw, s_sw = _robust_block_scale(x_slow, fs)
        z_slow_map = (np.abs(x_slow - c_sw) / s_sw).astype(np.float32)

        # Broadband Janca log-env Z-score from sign_maps["broadband"] inverse logit
        bb_s = np.clip(sign_maps["broadband"].astype(np.float64), 1e-5, 1.0 - 1e-5)
        z_bb_map = (cfg.z0_broadband + np.log(bb_s / (1.0 - bb_s)) / cfg.broadband_sigmoid_slope).astype(np.float32)

        coinc = max(int(round(cfg.coincidence_sec * fs)), 1)
        w75 = max(int(round(0.075 * fs)), 3)
        w125 = max(int(round(0.125 * fs)), 4)
        w250 = max(int(round(0.25 * fs)), 6)
        w80 = max(int(round(0.08 * fs)), 3)
        w380 = max(int(round(0.38 * fs)), 10)

        for p in peaks:
            pi = int(p)
            lo = max(0, pi - coinc)
            hi = min(n_samp, pi + coinc + 1)

            # Exact v4 features
            v4_feats = _extract_peak_features(
                pi, xv, x_hf, iso_map, sign_maps, combined, vnames, shafts, loc_w, fs, cfg
            )
            v4_feats.pop("det_channels", None)
            v4_feats.pop("channel_scores", None)

            cp = combined[:, lo:hi].max(axis=1)
            b = int(np.argmax(cp))
            wb = loc_w[b]
            if n_valid > 1:
                lw = wb * cp
                bl = int(np.argmax(lw))
                wl = float(wb[bl])
                far_mask = wb < 0.25
                s_far_med = float(np.median(cp[far_mask])) if far_mask.any() else float(np.median(cp))
            else:
                bl = b
                wl = 0.0
                s_far_med = 0.0
            bg_med = float(np.median(cp))
            has_nbr = bool(v4_feats["has_local_neighbor"])

            # Un-collapsed Z-scores
            zw35 = float(z_wav_scales[0][b, lo:hi].max())
            zw75 = float(z_wav_scales[1][b, lo:hi].max())
            zw140 = float(z_wav_scales[2][b, lo:hi].max())
            zw_max_all = np.maximum(np.maximum(z_wav_scales[0][:, lo:hi].max(axis=1), z_wav_scales[1][:, lo:hi].max(axis=1)), z_wav_scales[2][:, lo:hi].max(axis=1))
            zw_loc2 = float(wl * zw_max_all[bl]) if (n_valid > 1 and has_nbr) else 0.72 * max(zw35, zw75, zw140)

            z_sl_1 = float(z_spike_log_map[b, lo:hi].max())
            z_sl_2 = float(wl * z_spike_log_map[bl, lo:hi].max()) if (n_valid > 1 and has_nbr) else 0.72 * z_sl_1
            z_tk_1 = float(z_tkeo_map[b, lo:hi].max())
            z_tk_2 = float(wl * z_tkeo_map[bl, lo:hi].max()) if (n_valid > 1 and has_nbr) else 0.72 * z_tk_1
            z_ptp_1 = float(z_ptp_map[b, lo:hi].max())
            z_slope_1 = float(z_slope_map[b, lo:hi].max())
            z_bb_1 = float(z_bb_map[b, lo:hi].max())

            # Un-collapsed morphology features
            iso_hf_pk = iso_map[:, lo:hi].max(axis=1)
            iso_hf_1 = float(iso_hf_pk[b])
            iso_hf_blend = (iso_hf_1 + wl * float(iso_hf_pk[bl])) / (1.0 + wl) if (n_valid > 1 and has_nbr and wl > 0) else iso_hf_1
            iso_bb_1 = float(iso_bb_map[b, lo:hi].max())

            seg_hf = x_hf[b, max(0, pi - w125) : min(n_samp, pi + w125)]
            kurt_hf = float(stats.kurtosis(seg_hf)) if len(seg_hf) > 8 else 0.0

            seg_bb = xv[b, max(0, pi - w125) : min(n_samp, pi + w125)]
            kurt_bb = float(stats.kurtosis(seg_bb)) if len(seg_bb) > 8 else 0.0
            h_mob, h_comp = _hjorth(seg_bb)

            if len(seg_bb) >= 16:
                psd = np.abs(np.fft.rfft(seg_bb * np.hanning(len(seg_bb)))) ** 2
                ps = float(psd.sum())
                if ps > 1e-12:
                    pr = psd / ps
                    spec_ent = float(-np.sum(pr * np.log(pr + 1e-12)) / np.log(len(pr)))
                else:
                    spec_ent = 0.3
            else:
                spec_ent = 0.3

            seg_abs_hf = np.abs(x_hf[b, max(0, pi - w250) : min(n_samp, pi + w250)])
            m_abs = float(seg_abs_hf.max()) if seg_abs_hf.size else 0.0
            if m_abs > 0:
                pks_o, _ = signal.find_peaks(seg_abs_hf, height=0.5 * m_abs, distance=max(int(round(0.025 * fs)), 1))
                n_osc = float(len(pks_o))
            else:
                n_osc = 6.0

            seg_mid_lo = max(0, pi - w125)
            seg_mid = x_mid[b, seg_mid_lo : min(n_samp, pi + w125)]
            hw_ms = _half_width_ms(seg_mid, pi - seg_mid_lo, fs)

            # Post-spike slow wave (after-going 1-4 Hz wave in +80..+380ms minus pre-spike -380..-80ms)
            sw_after_seg = z_slow_map[b, min(n_samp, pi + w80) : min(n_samp, pi + w380)]
            sw_pre_seg = z_slow_map[b, max(0, pi - w380) : max(0, pi - w80)]
            sw_after = float(sw_after_seg.max()) if sw_after_seg.size else 0.0
            sw_pre = float(sw_pre_seg.max()) if sw_pre_seg.size else 0.0
            slow_wave_after = sw_after - 0.5 * sw_pre

            # Sharpness ratio: 15-60 Hz RMS / (1-4 Hz RMS + eps) inside +/-75 ms
            hf_core = x_hf[b, max(0, pi - w75) : min(n_samp, pi + w75)]
            sw_core = x_slow[b, max(0, pi - w75) : min(n_samp, pi + w75)]
            sharp_ratio = float(np.sqrt(np.mean(hf_core**2) + 1e-12) / np.sqrt(np.mean(sw_core**2) + 1e-12))

            peak_sec = pad_lo + float(pi) / fs
            rows.append(
                {
                    "subject_id": rec.subject_id,
                    "peak_sec": round(peak_sec, 4),
                    "onset_sec": round(max(peak_sec - cfg.window_sec / 2.0, 0.0), 4),
                    "duration_sec": float(cfg.window_sec),
                    **v4_feats,
                    "z_wav_35": zw35,
                    "z_wav_75": zw75,
                    "z_wav_140": zw140,
                    "z_wav_loc2": zw_loc2,
                    "z_spike_log": z_sl_1,
                    "z_spike_log_loc2": z_sl_2,
                    "z_tkeo": z_tk_1,
                    "z_tkeo_loc2": z_tk_2,
                    "z_ptp": z_ptp_1,
                    "z_slope": z_slope_1,
                    "z_broadband": z_bb_1,
                    "flank_iso_hf": iso_hf_blend,
                    "flank_iso_bb": iso_bb_1,
                    "n_osc": n_osc,
                    "kurt_hf": kurt_hf,
                    "kurt_bb": kurt_bb,
                    "spec_ent": spec_ent,
                    "hjorth_mob": h_mob,
                    "hjorth_comp": h_comp,
                    "half_width_ms": hw_ms,
                    "slow_wave_after": slow_wave_after,
                    "sharpness_ratio": sharp_ratio,
                    "local_prominence": float(v4_feats["s1_score"]) - bg_med,
                    "focal_ratio": float(v4_feats["s2_local_raw"]) / max(s_far_med, 0.15),
                    "log_n_valid": float(np.log(max(n_valid / 12.0, 1.0))),
                }
            )
        cursor = nxt

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = deduplicate_candidates(df, merge_window_sec=cfg.merge_window_sec)
    # Compute exact v4 baseline confidence_score
    scored = rescore_candidates(df, cfg, apply_filters=False)
    scored["v4_conf"] = scored["confidence_score"].to_numpy(dtype=np.float64)
    return scored


def label_peaks_against_gt(df: pd.DataFrame, gt_map: dict[str, np.ndarray], tol_sec: float = 0.25) -> np.ndarray:
    """Binary training label: 1 if peak matches a ground-truth expert IED within tol_sec (greedy 1-to-1)."""
    y = np.zeros(len(df), dtype=int)
    for subj, g in df.groupby("subject_id"):
        gt = np.sort(gt_map.get(subj, np.array([])))
        if len(gt) == 0:
            continue
        idxs = g.index.to_numpy()
        pks = g["peak_sec"].to_numpy(dtype=np.float64)
        order = np.argsort(pks)
        pks_s = pks[order]
        idxs_s = idxs[order]
        used = np.zeros(len(pks_s), dtype=bool)
        for t in gt:
            pos = int(np.searchsorted(pks_s, t))
            best_j = -1
            best_d = tol_sec + 1.0
            for j in (pos - 1, pos, pos + 1):
                if 0 <= j < len(pks_s) and not used[j]:
                    d = abs(float(pks_s[j] - t))
                    if d <= tol_sec and d < best_d:
                        best_d = d
                        best_j = j
            if best_j >= 0:
                used[best_j] = True
                y[idxs_s[best_j]] = 1
    return y


def fit_predict_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
) -> dict[str, np.ndarray]:
    """Train Tier 1 (Logistic), Tier 2A (Monotone Shallow LGBM), and Tier 2B (Shallow LGBM)."""
    pos = max(int(y_tr.sum()), 1)
    neg = max(int(len(y_tr) - pos), 1)
    # Moderate class weight (sqrt ratio ~4x) balances recall & precision calibration without 1:1 collapse
    pos_w = float(np.clip(np.sqrt(neg / pos), 1.5, 6.0))
    sw = np.where(y_tr == 1, pos_w, 1.0)

    # Tier 1: L2-regularized Logistic Regression
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000, random_state=42))
    lr.fit(X_tr, y_tr, logisticregression__sample_weight=sw)
    p_lr = lr.predict_proba(X_te)[:, 1]

    # Tier 2A: Monotone-constrained Shallow LightGBM
    mono = [MONOTONE_MAP[c] for c in FEATURE_COLS]
    m_mono = lgb.LGBMClassifier(
        n_estimators=160,
        learning_rate=0.045,
        max_depth=3,
        num_leaves=6,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=10.0,
        monotone_constraints=mono,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    )
    m_mono.fit(X_tr, y_tr, sample_weight=sw)
    p_mono = m_mono.predict_proba(X_te)[:, 1]

    # Tier 2B: Unconstrained Shallow Regularized LightGBM
    m_free = lgb.LGBMClassifier(
        n_estimators=160,
        learning_rate=0.045,
        max_depth=3,
        num_leaves=7,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=10.0,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    )
    m_free.fit(X_tr, y_tr, sample_weight=sw)
    p_free = m_free.predict_proba(X_te)[:, 1]

    return {"T1_LogReg": p_lr, "T2A_MonoLGBM": p_mono, "T2B_FreeLGBM": p_free}


def eval_curve(
    df: pd.DataFrame,
    scores: np.ndarray,
    gt_map: dict[str, np.ndarray],
    dur_map: dict[str, float],
    subjs: list[str],
    tol_sec: float = 0.25,
) -> dict:
    """Evaluate continuous recall-vs-FP/min curve via greedy 1-to-1 matching on subjs."""
    dmin = sum(dur_map[s] for s in subjs) / 60.0
    sub_mask = df["subject_id"].isin(subjs).to_numpy()
    sub_df = df.loc[sub_mask, ["subject_id", "peak_sec"]].copy()
    sub_df["sc"] = scores[sub_mask]
    by_s = {s: g for s, g in sub_df.groupby("subject_id")}

    # Dense quantile + uniform threshold grid for exact recall matching
    q_grid = np.unique(np.concatenate([np.linspace(0.05, 0.98, 94), np.quantile(sub_df["sc"], np.linspace(0.05, 0.995, 120))]))
    pts = []
    for thr in q_grid:
        tp = fn = fp = 0
        s_recs = []
        for s in subjs:
            g = by_s.get(s)
            pks = g.loc[g["sc"] >= thr, "peak_sec"].to_numpy(float) if g is not None else np.array([])
            t, n, f = match_events(pks, gt_map[s], tol_sec=tol_sec)
            tp += t
            fn += n
            fp += f
            if len(gt_map[s]) > 0:
                s_recs.append(t / len(gt_map[s]))
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        pts.append(
            {
                "thr": float(thr),
                "rec": rec,
                "subj_rec": float(np.mean(s_recs)),
                "prec": prec,
                "f1": f1,
                "fp_m": fp / max(dmin, 1e-6),
                "tp_m": tp / max(dmin, 1e-6),
                "tp_fp": tp / max(fp, 1),
            }
        )

    # Approximate continuous PR-AUC (trapezoidal over sorted recall)
    pts_sorted = sorted(pts, key=lambda x: x["rec"])
    recs = np.array([p["rec"] for p in pts_sorted])
    precs = np.array([p["prec"] for p in pts_sorted])
    pr_auc = float(np.trapezoid(precs, recs))

    max_f1_pt = max(pts, key=lambda x: x["f1"])
    at_rec = {}
    for target in (0.92, 0.90, 0.85, 0.80, 0.75, 0.68):
        ok = [p for p in pts if p["rec"] >= target]
        at_rec[target] = min(ok, key=lambda p: p["fp_m"]) if ok else None

    return {"pr_auc": pr_auc, "max_f1": max_f1_pt, "at_rec": at_rec}


def print_comparison_table(title: str, results: dict[str, dict]) -> None:
    print(f"\n==================== {title} ====================")
    hdr = f"{'Model':18s} | {'PR-AUC':>6s} | {'MaxF1':>6s} | {'R92 FP/m':>8s} | {'R90 FP/m':>8s} | {'R85 FP/m':>8s} | {'R80 FP/m':>8s} | {'R75 FP/m':>8s} | {'R68 FP/m':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for name, res in results.items():
        cols = [f"{name:18s}", f"{res['pr_auc']:6.3f}", f"{res['max_f1']['f1']:6.3f}"]
        for target in (0.92, 0.90, 0.85, 0.80, 0.75, 0.68):
            pt = res["at_rec"][target]
            cols.append(f"{pt['fp_m']:8.1f}" if pt is not None else f"{'N/A':>8s}")
        print(" | ".join(cols))

    print("\n  Precision & Mean Subj Recall at Matched Recall (R90 / R85 / R80 / R75):")
    for name, res in results.items():
        parts = []
        for target in (0.90, 0.85, 0.80, 0.75):
            pt = res["at_rec"][target]
            if pt is not None:
                parts.append(f"R{int(target*100)}: P={100*pt['prec']:4.1f}% Subj={100*pt['subj_rec']:4.1f}% (thr={pt['thr']:.2f})")
            else:
                parts.append(f"R{int(target*100)}: N/A")
        print(f"    {name:16s} | " + " | ".join(parts))


def main() -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    cfg = DetectorConfig(floor_score=0.20)
    bids_dir = Path("data/public_bids")
    recs = discover_recordings(bids_dir)
    bids_disp = BidsEventsDisplayer(window_sec=0.3)

    gt_map: dict[str, np.ndarray] = {}
    dur_map: dict[str, float] = {}
    hospital_map: dict[str, str] = {}
    for info in recs:
        rec = load_recording(info)
        gt = bids_disp.get_candidates(rec)
        gt_map[rec.subject_id] = (gt["onset_sec"] + gt["duration_sec"] / 2.0).to_numpy(float) if not gt.empty else np.array([])
        dur_map[rec.subject_id] = float(rec.duration_sec)
        # Hospital from PowerLineFrequency (50Hz=TASMC, 60Hz=UCLA)
        jfiles = list(info.path.parent.glob("*_ieeg.json"))
        lf = json.loads(jfiles[0].read_text()).get("PowerLineFrequency", 50) if jfiles else 50
        hospital_map[rec.subject_id] = "TASMC" if lf == 50 else "UCLA"

    if BIDS_CACHE.exists():
        df = pd.read_parquet(BIDS_CACHE)
        print(f"Loaded cached BIDS ML features: {len(df)} peaks across {df['subject_id'].nunique()} subjects")
    else:
        t0 = time.perf_counter()
        parts = []
        for info in recs:
            rec = load_recording(info)
            parts.append(extract_recording_peaks(rec, cfg))
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(BIDS_CACHE, index=False)
        print(f"Extracted {len(df)} BIDS peaks ({len(FEATURE_COLS)} features) in {time.perf_counter()-t0:.1f}s")

    df["y"] = label_peaks_against_gt(df, gt_map, tol_sec=0.25)
    df["hospital"] = df["subject_id"].map(hospital_map)
    all_subjs = sorted(gt_map)
    tasmc_subjs = [s for s in all_subjs if hospital_map[s] == "TASMC"]
    ucla_subjs = [s for s in all_subjs if hospital_map[s] == "UCLA"]
    mtl_subjs = [f"sub-{i:02d}" for i in range(1, 16) if f"sub-{i:02d}" in gt_map]
    full_subjs = [f"sub-{i:02d}" for i in range(16, 26) if f"sub-{i:02d}" in gt_map]

    X = np.nan_to_num(df[FEATURE_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = df["y"].to_numpy(dtype=int)
    print(f"Stage-1A ceiling: {y.sum()} / {sum(len(v) for v in gt_map.values())} TPs ({100*y.sum()/sum(len(v) for v in gt_map.values()):.1f}%), {(y==0).sum()} hard negatives")

    # ---- Test A: 25-fold Leave-One-Subject-Out (LOSO) ----
    t0 = time.perf_counter()
    loso_preds = {k: np.zeros(len(df), dtype=np.float64) for k in ("T1_LogReg", "T2A_MonoLGBM", "T2B_FreeLGBM")}
    for s in all_subjs:
        te = (df["subject_id"] == s).to_numpy()
        tr = ~te
        preds = fit_predict_models(X[tr], y[tr], X[te])
        for k, v in preds.items():
            loso_preds[k][te] = v
    print(f"\nCompleted 25-fold LOSO training in {time.perf_counter()-t0:.1f}s")

    loso_res = {"v4_HandTuned": eval_curve(df, df["v4_conf"].to_numpy(float), gt_map, dur_map, all_subjs)}
    for k, sc in loso_preds.items():
        loso_res[k] = eval_curve(df, sc, gt_map, dur_map, all_subjs)
    print_comparison_table("TEST A: 25-Fold Leave-One-Subject-Out (ALL 25 BIDS Subjects, +/-0.25s)", loso_res)

    # ---- Test B: Cross-Hospital (UCLA <-> TASMC) ----
    xhosp_preds = {k: np.zeros(len(df), dtype=np.float64) for k in ("T1_LogReg", "T2A_MonoLGBM", "T2B_FreeLGBM")}
    for te_hosp in ("TASMC", "UCLA"):
        te = (df["hospital"] == te_hosp).to_numpy()
        tr = ~te
        preds = fit_predict_models(X[tr], y[tr], X[te])
        for k, v in preds.items():
            xhosp_preds[k][te] = v

    xhosp_res = {"v4_HandTuned": eval_curve(df, df["v4_conf"].to_numpy(float), gt_map, dur_map, all_subjs)}
    for k, sc in xhosp_preds.items():
        xhosp_res[k] = eval_curve(df, sc, gt_map, dur_map, all_subjs)
    print_comparison_table("TEST B: Cross-Hospital Pooled (UCLA->TASMC + TASMC->UCLA, ALL 25 Subjects)", xhosp_res)

    # Direction breakdowns
    for label, subjs in [("UCLA (16) -> TASMC (9)", tasmc_subjs), ("TASMC (9) -> UCLA (16)", ucla_subjs)]:
        sub_res = {"v4_HandTuned": eval_curve(df, df["v4_conf"].to_numpy(float), gt_map, dur_map, subjs)}
        for k, sc in xhosp_preds.items():
            sub_res[k] = eval_curve(df, sc, gt_map, dur_map, subjs)
        print_comparison_table(f"TEST B Detail: {label}", sub_res)

    # ---- Test C: Small MTL arrays (sub-01..15, L.G.) -> Full-montage large arrays (sub-16..25, D.E.) ----
    tr_mtl = df["subject_id"].isin(mtl_subjs).to_numpy()
    te_full = df["subject_id"].isin(full_subjs).to_numpy()
    full_preds_raw = fit_predict_models(X[tr_mtl], y[tr_mtl], X[te_full])
    c_res = {"v4_HandTuned": eval_curve(df, df["v4_conf"].to_numpy(float), gt_map, dur_map, full_subjs)}
    for k, p_te in full_preds_raw.items():
        full_vec = np.zeros(len(df), dtype=np.float64)
        full_vec[te_full] = p_te
        c_res[k] = eval_curve(df, full_vec, gt_map, dur_map, full_subjs)
    print_comparison_table("TEST C: Small MTL (sub-01..15, L.G.) -> Large Full-Montage (sub-16..25, D.E.)", c_res)

    # ---- Feature importance of full-BIDS Tier 2A Monotone LightGBM ----
    pos = max(int(y.sum()), 1)
    neg = max(int(len(y) - pos), 1)
    sw = np.where(y == 1, float(np.clip(np.sqrt(neg / pos), 1.5, 6.0)), 1.0)
    mono_full = lgb.LGBMClassifier(
        n_estimators=160,
        learning_rate=0.045,
        max_depth=3,
        num_leaves=6,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=10.0,
        monotone_constraints=[MONOTONE_MAP[c] for c in FEATURE_COLS],
        random_state=42,
        verbose=-1,
        n_jobs=4,
    )
    mono_full.fit(X, y, sample_weight=sw)
    imp = pd.Series(mono_full.booster_.feature_importance(importance_type="gain"), index=FEATURE_COLS).sort_values(ascending=False)
    print("\n=== Top 12 Features by Gain (Tier 2A Monotone LightGBM) ===")
    for feat, g in imp.head(12).items():
        print(f"  {feat:20s}: {g:8.1f}  (mono={MONOTONE_MAP[feat]:+d})")

    # ---- Test D: Rambam Patient3 (first 120s, 86 ch) sanity check ----
    p3_path = Path("data/rambam/Patient3_ieeg_20260716_025051.parquet")
    if p3_path.exists():
        if RAMBAM_CACHE.exists():
            p3_df = pd.read_parquet(RAMBAM_CACHE)
        else:
            rec_p3 = load_recording(RecordingInfo("rambam", "Patient3", p3_path))
            p3_df = extract_recording_peaks(rec_p3, cfg, tmax_limit=120.0)
            p3_df.to_parquet(RAMBAM_CACHE, index=False)
        X_p3 = np.nan_to_num(p3_df[FEATURE_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        p3_preds = fit_predict_models(X, y, X_p3)
        print("\n=== TEST D: Rambam Patient3 Sanity Check (first 120s, 86 ch, 7 shafts) ===")
        print("  Candidate rate (/min) at the threshold that gives R90 / R85 / R75 on BIDS LOSO:")
        for name, sc in [("v4_HandTuned", p3_df["v4_conf"].to_numpy(float)), *p3_preds.items()]:
            rates = []
            for target in (0.90, 0.85, 0.75):
                thr = loso_res[name]["at_rec"][target]["thr"]
                cnt = int((sc >= thr).sum())
                rates.append(f"R{int(target*100)}(thr={thr:.2f}): {cnt/2.0:5.1f}/min")
            print(f"    {name:16s} | " + " | ".join(rates))


if __name__ == "__main__":
    main()
