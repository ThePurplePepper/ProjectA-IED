"""Two-stage hybrid IED detector: v4 peak proposer + imbalance-regularized LightGBM meta-scorer.

Combines three complementary feature families on peak-centered windows (zero leakable
whole-channel stats such as ``chan_ptp`` or ``chan_kurt``):
  1. Falach et al. (2024) 12 non-leaking epoch features on a locally robust-Z-scored 250 ms
     window at 1000 Hz centered on each v4 Stage-1A peak (PTP, Sample Entropy, Kurtosis,
     Hjorth mobility & complexity, and 7 DWT Teager-Kaiser energy subbands).
  2. v4 temporal & morphology features (5 v4 signs, flanking isolation, oscillation count,
     post-spike slow-wave prominence, and spike half-width).
  3. Cross-channel spatial verification features passed directly as classifier inputs
     (same-shaft & local-neighbor co-activation, spatial focal prominence, active channel
     fraction for global-artifact rejection, and best-neighbor peak-centered PTP).

Supports both Monopolar (``bipolar=False``) and Bipolar (``bipolar=True``) montages.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import antropy as ant
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.stats as sp_stats
from mne_features.feature_extraction import extract_features
from scipy import ndimage, signal

from ied_detector.data_loader import Recording
from ied_detector.detector import (
    DetectorConfig,
    _combine_signs,
    _compute_sign_maps,
    _extract_peak_features,
    _get_locality_matrix,
    _preprocess_chunk,
    _robust_block_scale,
    deduplicate_candidates,
)
from ied_detector.signal_utils import bandpass, is_bipolar_name, is_within_shaft_bipolar, notch, shaft_of, to_bipolar

FALACH_12_EPOCH_COLS: tuple[str, ...] = (
    "falach_ptp_amp",
    "falach_samp_entropy",
    "falach_kurtosis",
    "falach_hjorth_mobility",
    "falach_hjorth_complexity",
    "falach_tke_0_std",
    "falach_tke_1_mean",
    "falach_tke_1_std",
    "falach_tke_2_std",
    "falach_tke_3_std",
    "falach_tke_5_mean",
    "falach_tke_5_std",
)

V4_TEMPORAL_COLS: tuple[str, ...] = (
    "sign_wavelet",
    "sign_tkeo",
    "sign_amp_slope",
    "sign_broadband",
    "sign_transient",
    "base_score",
    "flank_iso_hf",
    "flank_iso_bb",
    "n_osc",
    "slow_wave_after",
    "half_width_ms",
)

CROSS_CHANNEL_COLS: tuple[str, ...] = (
    "s1_score",
    "s2_local_raw",
    "s_local_top2",
    "s_same_shaft",
    "local_prominence",
    "focal_ratio",
    "n_local_channels",
    "n_same_shaft",
    "n_channels",
    "active_chan_frac",
    "has_local_neighbor",
    "nbr_falach_ptp",
)

HYBRID_FEATURE_COLS: tuple[str, ...] = (
    *FALACH_12_EPOCH_COLS,
    *V4_TEMPORAL_COLS,
    *CROSS_CHANNEL_COLS,
)

# Exact mne-features Teager-Kaiser column names matching Falach et al. (2024)
_TKE_MAP: dict[str, str] = {
    "teager_kaiser_energy_0_std": "falach_tke_0_std",
    "teager_kaiser_energy_1_mean": "falach_tke_1_mean",
    "teager_kaiser_energy_1_std": "falach_tke_1_std",
    "teager_kaiser_energy_2_std": "falach_tke_2_std",
    "teager_kaiser_energy_3_std": "falach_tke_3_std",
    "teager_kaiser_energy_5_mean": "falach_tke_5_mean",
    "teager_kaiser_energy_5_std": "falach_tke_5_std",
}


def make_hybrid_lgbm(random_state: int = 42, n_jobs: int = 4) -> lgb.LGBMClassifier:
    """Imbalance-stable regularized shallow LightGBM for Stage-2 candidate scoring."""
    return lgb.LGBMClassifier(
        learning_rate=0.04,
        n_estimators=220,
        num_leaves=15,
        max_depth=5,
        min_child_samples=60,
        min_child_weight=1.0,
        reg_alpha=1.0,
        reg_lambda=5.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=-1,
    )


def _condition_chunk_1khz_montage(
    raw: np.ndarray,
    ch_names: list[str],
    sfreq: float,
    bipolar: bool,
    line_freq: float | None,
) -> tuple[np.ndarray, list[str], float]:
    """Prepare montage-matched 1000 Hz signals for extracting Falach's 12 peak-centered features."""
    x = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    # Apply exact same montage selection rule as detector._preprocess_chunk
    file_bip = [i for i, c in enumerate(ch_names) if is_within_shaft_bipolar(c)]
    mono = [i for i, c in enumerate(ch_names) if not is_bipolar_name(c)]
    if bipolar:
        if file_bip:
            x = x[file_bip]
            names = [ch_names[i] for i in file_bip]
        elif mono:
            x, names, _ = to_bipolar(x[mono], [ch_names[i] for i in mono])
        else:
            names = list(ch_names)
    else:
        if mono:
            x = x[mono]
            names = [ch_names[i] for i in mono]
        else:
            names = list(ch_names)

    if x.size == 0:
        return x, names, 1000.0

    fs = float(sfreq)
    need_resample = abs(fs - 1000.0) > 1e-3
    if need_resample:
        frac = Fraction(1000.0 / fs).limit_denominator(1024)
        x = signal.resample_poly(x, frac.numerator, frac.denominator, axis=-1)
        fs = 1000.0
        x = bandpass(x, fs, l_freq=0.1, h_freq=495.0, order=4)
        lf = line_freq or 50.0
        if 0 < lf < fs / 2.0:
            x = notch(x, fs, freq=lf, harmonics=True)

    # Local robust per-channel scaling (recording-length invariant, immune to spike inflation!)
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    scale = np.maximum(1.4826 * mad, np.std(x, axis=1, keepdims=True) * 0.25)
    scale = np.where(scale > 1e-12, scale, 1.0)
    x_norm = (x - med) / scale
    return x_norm, names, fs


def _half_width_ms(seg_mid: np.ndarray, center_offset: int, fs: float) -> float:
    if len(seg_mid) < 5:
        return 100.0
    a = np.abs(seg_mid)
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


def _compute_falach_12_batch(epochs_1khz: np.ndarray, fs: float = 1000.0) -> pd.DataFrame:
    """Compute Falach's exact 12 non-leaking epoch features on shape ``(n_peaks, 250)``."""
    n = len(epochs_1khz)
    if n == 0:
        return pd.DataFrame(columns=list(FALACH_12_EPOCH_COLS))

    mobility, complexity = ant.hjorth_params(epochs_1khz, axis=1)
    kurt = sp_stats.kurtosis(epochs_1khz, axis=1)
    ptp_amp = np.ptp(epochs_1khz, axis=1)
    samp_ent = np.array([ant.sample_entropy(ep) for ep in epochs_1khz], dtype=np.float64)

    x_tk = extract_features(
        epochs_1khz[:, np.newaxis, :],
        fs,
        ["teager_kaiser_energy"],
        return_as_df=True,
    )
    x_tk.columns = [f"{a}_{b.replace('ch0_', '')}" for a, b in x_tk.columns]
    x_tk = x_tk.reset_index(drop=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    data: dict[str, np.ndarray] = {
        "falach_ptp_amp": np.nan_to_num(ptp_amp, nan=0.0, posinf=0.0, neginf=0.0),
        "falach_samp_entropy": np.nan_to_num(samp_ent, nan=0.0, posinf=0.0, neginf=0.0),
        "falach_kurtosis": np.nan_to_num(kurt, nan=0.0, posinf=0.0, neginf=0.0),
        "falach_hjorth_mobility": np.nan_to_num(mobility, nan=0.0, posinf=0.0, neginf=0.0),
        "falach_hjorth_complexity": np.nan_to_num(complexity, nan=0.0, posinf=0.0, neginf=0.0),
    }
    for src_col, dst_col in _TKE_MAP.items():
        data[dst_col] = x_tk[src_col].to_numpy(dtype=np.float64) if src_col in x_tk.columns else np.zeros(n)

    return pd.DataFrame(data, columns=list(FALACH_12_EPOCH_COLS))


def extract_hybrid_candidates(
    rec: Recording,
    cfg: DetectorConfig,
    *,
    tmin: float = 0.0,
    tmax: float | None = None,
) -> pd.DataFrame:
    """Run v4 Stage-1A peak proposal and extract all 35 Option-B hybrid features per peak."""
    cont_signs = ("wavelet", "tkeo", "amp_slope", "broadband")
    dur = float(rec.duration_sec) if tmax is None else min(float(rec.duration_sec), float(tmax))
    cursor = max(0.0, float(tmin))

    meta_rows: list[dict] = []
    primary_epochs: list[np.ndarray] = []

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

        # Prepare 1000 Hz montage-matched chunk ONCE per chunk for peak-centered Falach 12 features
        x_1k, names_1k, fs_1k = _condition_chunk_1khz_montage(raw, ch_names, rec.sfreq, cfg.bipolar, rec.line_freq or cfg.line_freq)
        idx_1k = {name: i for i, name in enumerate(names_1k)}
        n_1k = x_1k.shape[1] if x_1k.size else 0
        win_1k = 250
        half_1k = win_1k // 2

        # Additional v4 temporal morphology maps on xv (256 Hz)
        bb_abs = np.abs(xv)
        bb_c = ndimage.uniform_filter1d(bb_abs, size=max(int(round(0.10 * fs)), 3), axis=-1, mode="nearest")
        bb_f = ndimage.uniform_filter1d(bb_abs, size=max(int(round(0.80 * fs)), 9), axis=-1, mode="nearest")
        iso_bb_map = (bb_c / np.maximum(bb_f, 1e-6)).astype(np.float32)

        x_mid = bandpass(xv, fs, l_freq=cfg.spike_band_low, h_freq=min(cfg.spike_band_high, 0.45 * fs), order=4)
        x_slow = bandpass(xv, fs, l_freq=1.0, h_freq=4.0, order=3)
        c_sw, s_sw = _robust_block_scale(x_slow, fs)
        z_slow_map = (np.abs(x_slow - c_sw) / s_sw).astype(np.float32)

        coinc = max(int(round(cfg.coincidence_sec * fs)), 1)
        w125 = max(int(round(0.125 * fs)), 4)
        w250 = max(int(round(0.25 * fs)), 6)
        w80 = max(int(round(0.08 * fs)), 3)
        w380 = max(int(round(0.38 * fs)), 10)

        for p in peaks:
            pi = int(p)
            lo = max(0, pi - coinc)
            hi = min(n_samp, pi + coinc + 1)

            v4_feats = _extract_peak_features(
                pi, xv, x_hf, iso_map, sign_maps, combined, vnames, shafts, loc_w, fs, cfg
            )
            det_channels = v4_feats.pop("det_channels", [])
            channel_scores = v4_feats.pop("channel_scores", {})

            cp = combined[:, lo:hi].max(axis=1)
            b = int(np.argmax(cp))
            wb = loc_w[b]
            if n_valid > 1:
                lw = wb * cp
                bl = int(np.argmax(lw))
                far_mask = wb < 0.25
                s_far_med = float(np.median(cp[far_mask])) if far_mask.any() else float(np.median(cp))
            else:
                bl = b
                s_far_med = 0.0

            s1 = float(v4_feats["s1_score"])
            local_prom = float(s1 - s_far_med)
            focal_ratio = float(local_prom / max(s1, 1e-4))
            active_frac = float(v4_feats["n_channels"] / max(n_valid, 1))

            # Temporal/morphology features at primary channel b
            iso_hf_val = float(iso_map[b, lo:hi].max())
            iso_bb_val = float(iso_bb_map[b, lo:hi].max())

            # Oscillation cycle count on x_hf within +/-125 ms
            seg_hf = x_hf[b, max(0, pi - w125) : min(n_samp, pi + w125 + 1)]
            if len(seg_hf) >= 5:
                hf_a = np.abs(seg_hf)
                hf_pk = float(hf_a.max())
                n_osc = int(len(signal.find_peaks(hf_a, height=0.35 * hf_pk, distance=max(int(round(0.015 * fs)), 1))[0])) if hf_pk > 1e-6 else 0
            else:
                n_osc = 0

            # Post-spike slow wave (80..380 ms after peak)
            sw_lo = min(n_samp, pi + w80)
            sw_hi = min(n_samp, pi + w380)
            slow_after = float(z_slow_map[b, sw_lo:sw_hi].max()) if sw_hi > sw_lo else 0.0

            # Half-width of main spike deflection
            mw_lo = max(0, pi - w250)
            mw_hi = min(n_samp, pi + w250 + 1)
            hw_ms = _half_width_ms(x_mid[b, mw_lo:mw_hi], pi - mw_lo, fs)

            # Extract 250 ms peak-centered 1000 Hz window on primary channel b & best local neighbor bl
            peak_rel_sec = pi / fs
            c1k = int(round(peak_rel_sec * fs_1k))
            e_lo = c1k - half_1k
            e_hi = e_lo + win_1k
            if e_lo < 0:
                e_lo, e_hi = 0, min(win_1k, n_1k)
            elif e_hi > n_1k:
                e_hi, e_lo = n_1k, max(0, n_1k - win_1k)

            ch_b = vnames[b]
            if ch_b in idx_1k and (e_hi - e_lo) == win_1k:
                ep_b = x_1k[idx_1k[ch_b], e_lo:e_hi].copy()
            else:
                ep_b = np.zeros(win_1k, dtype=np.float64)
            primary_epochs.append(ep_b)

            ch_bl = vnames[bl]
            if n_valid > 1 and bool(v4_feats["has_local_neighbor"]) and ch_bl in idx_1k and (e_hi - e_lo) == win_1k:
                nbr_ptp = float(np.ptp(x_1k[idx_1k[ch_bl], e_lo:e_hi]))
            else:
                nbr_ptp = 0.0

            peak_abs_sec = pad_lo + peak_rel_sec
            onset_sec = max(0.0, peak_abs_sec - 0.5 * cfg.window_sec)
            meta_rows.append(
                {
                    "event_id": f"{rec.recording_id}-hybrid-t{int(round(peak_abs_sec * 1000)):09d}ms",
                    "subject_id": rec.subject_id,
                    "onset_sec": round(onset_sec, 4),
                    "duration_sec": float(cfg.window_sec),
                    "peak_sec": round(peak_abs_sec, 4),
                    "channels": det_channels,
                    "channel_scores": channel_scores,
                    "primary_channel": ch_b,
                    "confidence_score": float(v4_feats["base_score"]),  # placeholder for deduplication
                    **v4_feats,
                    "flank_iso_hf": iso_hf_val,
                    "flank_iso_bb": iso_bb_val,
                    "n_osc": float(n_osc),
                    "slow_wave_after": slow_after,
                    "half_width_ms": hw_ms,
                    "local_prominence": local_prom,
                    "focal_ratio": focal_ratio,
                    "active_chan_frac": active_frac,
                    "has_local_neighbor": float(int(bool(v4_feats["has_local_neighbor"]))),
                    "nbr_falach_ptp": nbr_ptp,
                }
            )
        cursor = nxt

    if not meta_rows:
        return pd.DataFrame(columns=["event_id", "subject_id", "onset_sec", "duration_sec", "peak_sec", *HYBRID_FEATURE_COLS])

    falach_df = _compute_falach_12_batch(np.vstack(primary_epochs), fs=1000.0)
    meta_df = pd.DataFrame(meta_rows).reset_index(drop=True)
    full_df = pd.concat([meta_df, falach_df], axis=1)
    full_df = deduplicate_candidates(full_df, merge_window_sec=cfg.merge_window_sec)
    return full_df.reset_index(drop=True)
