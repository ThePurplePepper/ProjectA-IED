"""High-recall multi-sign & multi-channel IED candidate detector (v3).

Unsupervised, zero-training Stage-1 candidate proposer grounded in:
- Falach et al. (2024): peak-to-peak amplitude, subband Teager-Kaiser energy (TKEO),
  slope/sharpness, kurtosis, and broadband spectral entropy.
- Quon et al. / AiED (2022) & Janca et al. (2015): multi-scale spike wavelet matching
  (35-140 ms), 10-60 Hz & 4-45 Hz log-envelope modeling, and broadband perturbation.
- Antoniades et al. (2017): continuous multi-channel co-activation (2nd-strongest channel
  and same-shaft neighbor strength), same-shaft preference on large arrays, and N-channel
  extreme-value correction.

Processing runs chunk-by-chunk (e.g. 30 s aligned with parquet row groups) with internal
decimation to ~250-256 Hz so multi-hour 4096 Hz recordings stay fast and low-memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import fft, ndimage, signal, stats

from ied_detector.data_loader import Recording
from ied_detector.signal_utils import bandpass, is_bipolar_name, notch, shaft_of, to_bipolar

SIGN_NAMES: tuple[str, ...] = ("wavelet", "tkeo", "amp_slope", "broadband", "transient")
SIGN_LABELS: dict[str, str] = {
    "wavelet": "Multi-scale wavelet & 4-45 Hz spike band (Paper 3)",
    "tkeo": "Subband 15-60 Hz log-TKEO energy (Paper 1)",
    "amp_slope": "Amplitude & slope surge (Paper 1)",
    "broadband": "Log-envelope 10-60 Hz (Janca / Paper 3)",
    "transient": "Transient / anti-spindle & entropy (Papers 1 & 3)",
}
SIGN_SHORT: dict[str, str] = {
    "wavelet": "WAV",
    "tkeo": "TKEO",
    "amp_slope": "AMP",
    "broadband": "LOGHF",
    "transient": "TRNS",
}


@dataclass(frozen=True)
class DetectorConfig:
    """Parameters for chunked signal conditioning, sign extraction, and multi-channel scoring."""

    # Chunking & internal preprocessing
    chunk_sec: float = 30.0
    margin_sec: float = 2.0
    target_sfreq: float = 256.0
    bandpass_low: float = 1.0
    bandpass_high: float = 70.0
    spike_band_low: float = 4.0
    spike_band_high: float = 45.0
    tkeo_band_low: float = 15.0
    tkeo_band_high: float = 60.0
    broadband_low: float = 10.0
    broadband_high: float = 60.0
    line_freq: float | None = None  # None -> recording.line_freq or 50.0
    bipolar: bool = False
    bad_channel_mad_ratio: float = 8.0

    # Sign 1: multi-scale Ricker (Mexican-hat) spike/sharp-wave widths (seconds)
    wavelet_widths_sec: tuple[float, ...] = (0.035, 0.075, 0.140)

    # Robust z-score -> [0, 1] logistic mapping centers & steepness
    z0_wavelet: float = 5.5
    z0_spike_log: float = 2.2
    z0_tkeo_log: float = 2.3
    z0_amp_slope: float = 5.0
    z0_broadband: float = 2.3
    sigmoid_slope: float = 0.55
    spike_log_slope: float = 0.95
    tkeo_log_slope: float = 0.85
    broadband_sigmoid_slope: float = 1.15

    # Peak extraction & cross-channel co-activation
    floor_score: float = 0.20
    coactive_score: float = 0.35
    coincidence_sec: float = 0.07
    merge_window_sec: float = 0.20
    window_sec: float = 0.30

    # Multi-channel weighting, N-channel extreme-value adjustment & artifact guard
    use_multichannel_factor: bool = True
    min_channels: int = 2
    single_channel_factor: float = 0.50
    n_channel_ref: int = 12
    n_channel_penalty_k: float = 0.08
    same_shaft_min_array: int = 20
    cross_shaft_only_factor: float = 0.72
    global_artifact_min_channels: int = 40
    global_artifact_frac: float = 0.92
    global_artifact_penalty: float = 0.50

    # Calibration onto [0, 1] so intuitive thresholds sit in [0.50, 0.85]
    cal_center: float = 0.46
    cal_slope: float = 5.5

    # Active signs & decision threshold (applied in rescore_candidates for instant GUI updates)
    active_signs: tuple[str, ...] = SIGN_NAMES
    confidence_threshold: float = 0.55

    def sign_weights(self) -> dict[str, float]:
        return {
            "wavelet": 0.90,
            "tkeo": 0.88,
            "amp_slope": 0.85,
            "broadband": 0.90,
            "transient": 0.88,
        }


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _ricker_wavelet(n_points: int, a: float) -> np.ndarray:
    """Zero-mean L2-normalized Ricker (Mexican-hat) wavelet."""
    t = np.arange(n_points, dtype=np.float64) - (n_points - 1) / 2.0
    x2 = (t / a) ** 2
    w = (1.0 - x2) * np.exp(-0.5 * x2)
    w -= w.mean()
    norm = np.linalg.norm(w)
    return w / norm if norm > 0 else w


def _robust_block_scale(arr: np.ndarray, sfreq: float, block_sec: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel robust center & scale computed as median across 1 s non-overlapping blocks.

    Following Quon et al. (2022), taking the median over 1-second windows prevents large spikes
    inside a few seconds from inflating the background scale while remaining immune to brief flats.
    Returns ``(center, scale)`` each of shape ``(n_ch, 1)``.
    """
    n_ch, n_samp = arr.shape
    block = max(int(round(block_sec * sfreq)), 16)
    n_blocks = n_samp // block
    if n_blocks >= 3:
        trimmed = arr[:, : n_blocks * block].reshape(n_ch, n_blocks, block)
        meds = np.median(trimmed, axis=2)
        mads = np.median(np.abs(trimmed - meds[:, :, None]), axis=2) * 1.4826
        center = np.median(meds, axis=1, keepdims=True)
        scale = np.median(mads, axis=1, keepdims=True)
    else:
        center = np.median(arr, axis=1, keepdims=True)
        scale = np.median(np.abs(arr - center), axis=1, keepdims=True) * 1.4826

    zero_mask = (~np.isfinite(scale)) | (scale <= 1e-9)
    if zero_mask.any():
        fallback = np.median(np.abs(arr - center), axis=1, keepdims=True) * 1.4826
        std_fb = np.std(arr, axis=1, keepdims=True)
        scale = np.where(zero_mask, np.where(fallback > 1e-9, fallback, std_fb), scale)
    scale = np.where((~np.isfinite(scale)) | (scale <= 1e-9), 1.0, scale)
    return center, scale


def _decimate_chunk(data: np.ndarray, sfreq: float, target_sfreq: float) -> tuple[np.ndarray, float]:
    """Anti-aliased integer decimation to ~target_sfreq (exact 16x for 4096->256, 8x for 2000->250)."""
    if sfreq <= target_sfreq * 1.25:
        return data, sfreq
    q = max(int(round(sfreq / target_sfreq)), 1)
    if q <= 1:
        return data, sfreq
    fs_out = sfreq / q
    cutoff = min(0.40 * fs_out, 0.45 * sfreq)
    sos = signal.butter(4, cutoff, btype="lowpass", fs=sfreq, output="sos")
    padlen = min(3 * 50, data.shape[-1] - 1)
    if data.shape[-1] > 4:
        data = signal.sosfiltfilt(sos, data, axis=-1, padlen=padlen)
    return np.ascontiguousarray(data[:, ::q]), fs_out


def _preprocess_chunk(
    data: np.ndarray,
    ch_names: list[str],
    sfreq: float,
    cfg: DetectorConfig,
    recording_line_freq: float | None = None,
) -> tuple[np.ndarray, list[str], float, np.ndarray]:
    """Condition a raw chunk for detection: montage selection, decimate, notch, bandpass, bad-ch mask."""
    x = np.asarray(data, dtype=np.float64)
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    names = list(ch_names)
    file_bip_idx = [i for i, c in enumerate(names) if is_bipolar_name(c)]
    mono_idx = [i for i, c in enumerate(names) if not is_bipolar_name(c)]

    if cfg.bipolar:
        if file_bip_idx:
            x = x[file_bip_idx]
            names = [names[i] for i in file_bip_idx]
        else:
            x, names, _ = to_bipolar(x, names)
    elif mono_idx:
        # Strictly exclude pre-computed bipolar derivations when running in monopolar mode so a
        # single contact spike is never double/triple-counted across monopolar + bipolar channels.
        x = x[mono_idx]
        names = [names[i] for i in mono_idx]

    if x.shape[0] == 0 or x.shape[1] < 16:
        return x, names, sfreq, np.zeros(x.shape[0], dtype=bool)

    x, fs = _decimate_chunk(x, sfreq, cfg.target_sfreq)

    line_f = cfg.line_freq if cfg.line_freq is not None else (recording_line_freq or 50.0)
    if line_f and line_f > 0 and line_f < fs / 2.0:
        x = notch(x, fs, freq=line_f, harmonics=True)

    hi = min(cfg.bandpass_high, 0.45 * fs)
    x = bandpass(x, fs, l_freq=cfg.bandpass_low, h_freq=hi, order=4)

    _, scales = _robust_block_scale(x, fs, block_sec=1.0)
    ch_scales = scales[:, 0]
    med_scale = float(np.median(ch_scales[ch_scales > 1e-6])) if np.any(ch_scales > 1e-6) else 1.0
    valid = (ch_scales > 1e-6) & (ch_scales <= cfg.bad_channel_mad_ratio * med_scale)
    return x, names, fs, valid


def _compute_sign_maps(
    x: np.ndarray, fs: float, cfg: DetectorConfig
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Compute per-channel continuous [0, 1] maps for the 4 continuous signs plus HF auxiliaries.

    Returns ``(sign_maps, x_hf, iso_map)`` where ``x_hf`` (10-60 Hz) and ``iso_map`` (100ms/800ms
    envelope ratio) are reused cheaply to compute the 5th transient/anti-spindle sign on peaks.
    """
    n_ch, n_samp = x.shape

    # ---- Sign 1: Multi-scale Ricker wavelet + 4-45 Hz log-spike-band envelope ----
    z_wav = np.zeros((n_ch, n_samp), dtype=np.float32)
    for width_sec in cfg.wavelet_widths_sec:
        a = max(width_sec * fs / 2.4, 1.2)
        half = max(int(round(3.5 * a)), 4)
        w = _ricker_wavelet(2 * half + 1, a)
        signed_resp = signal.oaconvolve(x, w[None, :], mode="same", axes=-1)
        c_w, sc = _robust_block_scale(signed_resp, fs)
        z_scale = (np.abs(signed_resp - c_w) / sc).astype(np.float32)
        np.maximum(z_wav, z_scale, out=z_wav)
    s_wav_raw = np.asarray(_sigmoid(cfg.sigmoid_slope * (z_wav - cfg.z0_wavelet)), dtype=np.float32)

    # 4-45 Hz spike-band log-envelope strips <4 Hz NREM slow waves & >45 Hz muscle noise
    sp_hi = min(cfg.spike_band_high, 0.45 * fs)
    x_mid = bandpass(x, fs, l_freq=cfg.spike_band_low, h_freq=sp_hi, order=4)
    mid_env = ndimage.maximum_filter1d(np.abs(x_mid), size=max(int(round(0.06 * fs)), 3), axis=-1, mode="nearest")
    log_mid = np.log(mid_env + 1e-6)
    c_lm, s_lm = _robust_block_scale(log_mid, fs)
    z_log_mid = ((log_mid - c_lm) / s_lm).astype(np.float32)
    s_mid_log = np.asarray(_sigmoid(cfg.spike_log_slope * (z_log_mid - cfg.z0_spike_log)), dtype=np.float32)
    s_wavelet = (0.55 * s_wav_raw + 0.45 * s_mid_log).astype(np.float32)

    # ---- Sign 2: Subband 15-60 Hz log-TKEO energy (Paper 1 kaiser 1-2 top SHAP) ----
    tk_hi = min(cfg.tkeo_band_high, 0.45 * fs)
    tk_lo = min(cfg.tkeo_band_low, tk_hi * 0.6)
    x_tk = bandpass(x, fs, l_freq=tk_lo, h_freq=tk_hi, order=4)
    tkeo = np.zeros_like(x_tk)
    tkeo[:, 1:-1] = np.abs(x_tk[:, 1:-1] ** 2 - x_tk[:, :-2] * x_tk[:, 2:])
    smooth_len = max(int(round(0.035 * fs)), 3)
    tkeo_env = np.sqrt(np.maximum(ndimage.uniform_filter1d(tkeo, size=smooth_len, axis=-1, mode="nearest"), 0.0))
    log_tkeo = np.log(tkeo_env + 1e-6)
    c_tk, s_tk = _robust_block_scale(log_tkeo, fs)
    z_tkeo = ((log_tkeo - c_tk) / s_tk).astype(np.float32)
    s_tkeo = np.asarray(_sigmoid(cfg.tkeo_log_slope * (z_tkeo - cfg.z0_tkeo_log)), dtype=np.float32)

    # ---- Sign 3: Peak-to-peak amplitude & slope surge (Paper 1 #1 SHAP + Geva-Sagiv) ----
    ptp_len = max(int(round(0.12 * fs)), 3)
    ptp = ndimage.maximum_filter1d(x, size=ptp_len, axis=-1, mode="nearest") - ndimage.minimum_filter1d(
        x, size=ptp_len, axis=-1, mode="nearest"
    )
    c_ptp, s_ptp = _robust_block_scale(ptp, fs)
    z_ptp = np.maximum((ptp - c_ptp) / s_ptp, 0.0)

    dx = np.abs(np.diff(x, axis=-1, prepend=x[:, :1]))
    slope_len = max(int(round(0.04 * fs)), 3)
    slope = ndimage.maximum_filter1d(dx, size=slope_len, axis=-1, mode="nearest")
    c_sl, s_sl = _robust_block_scale(slope, fs)
    z_slope = np.maximum((slope - c_sl) / s_sl, 0.0)
    z_amp_slope = np.sqrt(z_ptp * z_slope).astype(np.float32)
    s_amp_slope = np.asarray(_sigmoid(cfg.sigmoid_slope * (z_amp_slope - cfg.z0_amp_slope)), dtype=np.float32)

    # ---- Sign 4: Janca-style 10-60 Hz log-envelope Z-score (strips slow sleep waves & skew) ----
    bb_hi = min(cfg.broadband_high, 0.45 * fs)
    bb_lo = min(cfg.broadband_low, bb_hi * 0.6)
    x_hf = bandpass(x, fs, l_freq=bb_lo, h_freq=bb_hi, order=4)
    nfft = fft.next_fast_len(n_samp)
    env_hf = np.abs(signal.hilbert(x_hf, N=nfft, axis=-1))[:, :n_samp]
    log_env = np.log(env_hf + 1e-6)
    c_bb, s_bb = _robust_block_scale(log_env, fs)
    z_bb = ((log_env - c_bb) / s_bb).astype(np.float32)
    s_broadband = np.asarray(_sigmoid(cfg.broadband_sigmoid_slope * (z_bb - cfg.z0_broadband)), dtype=np.float32)

    # Flanking envelope isolation ratio (100ms spike core / 800ms local background -> rejects spindles)
    e_center = ndimage.uniform_filter1d(env_hf, size=max(int(round(0.10 * fs)), 3), axis=-1, mode="nearest")
    e_flank = ndimage.uniform_filter1d(env_hf, size=max(int(round(0.80 * fs)), 9), axis=-1, mode="nearest")
    iso_map = (e_center / np.maximum(e_flank, 1e-6)).astype(np.float32)

    maps = {
        "wavelet": s_wavelet,
        "tkeo": s_tkeo,
        "amp_slope": s_amp_slope,
        "broadband": s_broadband,
    }
    return maps, x_hf, iso_map


def _combine_signs(
    sign_maps: dict[str, np.ndarray],
    active_signs: Sequence[str],
    weights: dict[str, float],
) -> np.ndarray:
    """High-recall soft-OR + consensus mean blend across active signs, returning values in [0, 1]."""
    active = [s for s in active_signs if s in sign_maps]
    if not active:
        first = next(iter(sign_maps.values()))
        return np.zeros_like(first)
    one_minus = np.ones_like(sign_maps[active[0]], dtype=np.float32)
    sum_s = np.zeros_like(one_minus)
    for name in active:
        s = sign_maps[name]
        one_minus *= 1.0 - float(weights.get(name, 0.85)) * s
        sum_s += s
    soft_or = 1.0 - one_minus
    mean_s = sum_s / len(active)
    return np.clip(0.45 * soft_or + 0.55 * mean_s, 0.0, 1.0)


def _transient_sign(
    x: np.ndarray,
    x_hf: np.ndarray,
    iso_map: np.ndarray,
    ch_order: np.ndarray,
    p: int,
    lo: int,
    hi: int,
    fs: float,
) -> float:
    """5th sign: transient isolation, anti-spindle cycle count, HF kurtosis, and spectral entropy.

    True IEDs are brief, non-rhythmic, broadband transients (high flanking isolation, few
    oscillation cycles, positive 10-60 Hz kurtosis, high spectral entropy), whereas sleep spindles
    and sustained oscillatory bursts have many cycles, low isolation, and narrowband spectra.
    """
    n_samp = x.shape[1]
    best = int(ch_order[0])
    w125 = max(int(round(0.125 * fs)), 4)
    w250 = max(int(round(0.25 * fs)), 6)

    # 1) Flanking isolation ratio (blend primary + 2nd channel when multi-channel)
    iso_pk = iso_map[:, lo:hi].max(axis=1)
    iso1 = float(iso_pk[best])
    iso2 = float(iso_pk[ch_order[1]]) if len(ch_order) > 1 else iso1
    s_iso = float(_sigmoid(1.5 * (0.5 * iso1 + 0.5 * iso2 - 1.85)))

    # 2) 10-60 Hz kurtosis on 250ms window (peakedness)
    seg_hf = x_hf[best, max(0, p - w125) : min(n_samp, p + w125)]
    kurt_hf = float(stats.kurtosis(seg_hf)) if len(seg_hf) > 8 else 0.0
    s_kurt = float(_sigmoid(0.85 * (kurt_hf - 0.0)))

    # 3) Anti-spindle oscillation count in +/-250ms (spikes have ~1-3 peaks, spindles have 5-9+)
    seg_abs = np.abs(x_hf[best, max(0, p - w250) : min(n_samp, p + w250)])
    max_abs = float(seg_abs.max()) if seg_abs.size else 0.0
    if max_abs > 0:
        pks_osc, _ = signal.find_peaks(seg_abs, height=0.5 * max_abs, distance=max(int(round(0.025 * fs)), 1))
        n_osc = len(pks_osc)
    else:
        n_osc = 6
    s_nosc = float(_sigmoid(0.75 * (4.5 - n_osc)))

    # 4) Broadband spectral entropy on 250ms window (Paper 1 #2 SHAP & Paper 3 Grad-CAM)
    seg = x[best, max(0, p - w125) : min(n_samp, p + w125)]
    if len(seg) >= 16:
        psd = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        psd_sum = float(psd.sum())
        if psd_sum > 1e-12:
            probs = psd / psd_sum
            spec_ent = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(len(probs)))
        else:
            spec_ent = 0.3
    else:
        spec_ent = 0.3
    s_ent = float(_sigmoid(9.0 * (spec_ent - 0.36)))

    return float(np.clip(0.32 * s_iso + 0.28 * s_nosc + 0.22 * s_kurt + 0.18 * s_ent, 0.0, 1.0))


def channel_count_factor(
    n_channels: int,
    n_valid_channels: int,
    n_same_shaft: int = 2,
    *,
    use_factor: bool = True,
    single_channel_factor: float = 0.50,
    same_shaft_min_array: int = 20,
    cross_shaft_only_factor: float = 0.72,
    global_artifact_min_channels: int = 40,
    global_artifact_frac: float = 0.92,
    global_artifact_penalty: float = 0.50,
) -> float:
    """Confidence multiplier encoding cross-channel count, same-shaft propagation, and artifact guard."""
    if not use_factor:
        return 1.0
    if n_channels <= 1:
        factor = single_channel_factor
    elif n_channels == 2:
        factor = 0.93
    elif n_channels == 3:
        factor = 0.97
    else:
        factor = 1.0
    # On large arrays (>=20 contacts), penalize distant cross-probe-only coincidences with no same-shaft spread.
    if n_valid_channels >= same_shaft_min_array and n_channels >= 2 and n_same_shaft < 2:
        factor *= cross_shaft_only_factor
    if n_valid_channels >= global_artifact_min_channels and (n_channels / max(n_valid_channels, 1)) >= global_artifact_frac:
        factor *= global_artifact_penalty
    return float(factor)


def _format_description(row: dict, active_signs: Sequence[str]) -> str:
    parts = [f"{SIGN_SHORT[s]}:{row[f'sign_{s}']:.2f}" for s in active_signs if f"sign_{s}" in row]
    ch_note = f"{row['n_channels']}ch"
    if row.get("n_same_shaft", 0) >= 2:
        ch_note += f" ({row['n_same_shaft']} same-shaft)"
    if row.get("global_artifact", False):
        ch_note += " [global?]"
    det_str = f"{ch_note} | " + " ".join(parts)
    src = str(row.get("source_description", "") or "").strip()
    return f"{src} · Detector: {det_str}" if src else det_str


def _extract_peak_features(
    p: int,
    x_valid: np.ndarray,
    x_hf: np.ndarray,
    iso_map: np.ndarray,
    sign_maps: dict[str, np.ndarray],
    combined: np.ndarray,
    valid_names: list[str],
    shafts: list[str],
    fs: float,
    cfg: DetectorConfig,
) -> dict:
    """Compute per-sign and multi-channel features at sample index ``p`` inside a preprocessed chunk."""
    cont_signs = ("wavelet", "tkeo", "amp_slope", "broadband")
    n_valid = len(valid_names)
    coinc_half = max(int(round(cfg.coincidence_sec * fs)), 1)
    lo = max(0, int(p) - coinc_half)
    hi = min(combined.shape[1], int(p) + coinc_half + 1)

    ch_peaks = combined[:, lo:hi].max(axis=1)
    all_order = np.argsort(ch_peaks)[::-1]
    best_ch_idx = int(all_order[0])
    s1 = float(ch_peaks[best_ch_idx])
    s2 = float(ch_peaks[all_order[1]]) if n_valid > 1 else 0.0

    sh0 = shafts[best_ch_idx]
    same_sh = [float(ch_peaks[j]) for j in range(n_valid) if j != best_ch_idx and shafts[j] == sh0]
    s_same_sh = max(same_sh) if same_sh else s2

    coactive_mask = ch_peaks >= min(cfg.coactive_score, s1)
    coactive_idx = np.flatnonzero(coactive_mask)
    if len(coactive_idx) == 0:
        coactive_idx = np.array([best_ch_idx], dtype=int)
    order = coactive_idx[np.argsort(ch_peaks[coactive_idx])[::-1]]
    ev_channels = [valid_names[i] for i in order]
    n_ch = len(ev_channels)

    shaft_counts: dict[str, int] = {}
    for i in order:
        sh = shafts[i]
        shaft_counts[sh] = shaft_counts.get(sh, 0) + 1
    n_same_shaft = max(shaft_counts.values()) if shaft_counts else 0

    s_vals: dict[str, float] = {}
    for s in cont_signs:
        ch_s = sign_maps[s][:, lo:hi].max(axis=1)
        s_top1 = float(ch_s[order[0]])
        s_top2 = float(ch_s[order[1]]) if len(order) > 1 else (float(np.sort(ch_s)[-2]) if n_valid > 1 else s_top1)
        s_vals[s] = 0.65 * s_top1 + 0.35 * s_top2
    s_vals["transient"] = _transient_sign(x_valid, x_hf, iso_map, all_order, int(p), lo, hi, fs)

    is_global = (n_valid >= cfg.global_artifact_min_channels) and (
        (n_ch / max(n_valid, 1)) >= cfg.global_artifact_frac
    )
    return {
        "det_channels": ev_channels,
        "base_score": round(s1, 4),
        "s1_score": round(s1, 4),
        "s2_score": round(s2, 4),
        "s_same_shaft": round(s_same_sh, 4),
        "n_channels": int(n_ch),
        "n_valid_channels": int(n_valid),
        "n_same_shaft": int(n_same_shaft),
        "global_artifact": bool(is_global),
        **{f"sign_{s}": round(s_vals[s], 4) for s in SIGN_NAMES},
    }


def make_event_id(recording_id: str, peak_sec: float, prefix: str = "msdet") -> str:
    """Deterministic timestamp-keyed event ID so saved labels survive threshold/scan changes."""
    ms = int(round(peak_sec * 1000.0))
    return f"{recording_id}-{prefix}-t{ms:09d}ms"


def scan_chunk(
    recording: Recording,
    tmin: float,
    tmax: float,
    cfg: DetectorConfig | None = None,
    channels: list[str] | None = None,
) -> pd.DataFrame:
    """Scan ``[tmin, tmax)`` of ``recording`` and return raw permissive candidate rows.

    Stores all 5 per-sign scores plus multi-channel strength (``s1``, ``s2``, ``s_same_shaft``) so
    downstream threshold, ``min_channels``, and sign-toggle changes run in milliseconds.
    """
    cfg = cfg or DetectorConfig()
    tmin = max(0.0, float(tmin))
    tmax = min(float(recording.duration_sec), float(tmax))
    if tmax <= tmin:
        return empty_candidates_df()

    pad_lo = max(0.0, tmin - cfg.margin_sec)
    pad_hi = min(float(recording.duration_sec), tmax + cfg.margin_sec)
    _, raw, ch_names = recording.get_window(pad_lo, pad_hi, channels=channels)
    if raw.size == 0 or raw.shape[1] < 16:
        return empty_candidates_df()

    x, names, fs, valid = _preprocess_chunk(raw, ch_names, recording.sfreq, cfg, recording.line_freq)
    n_valid = int(valid.sum())
    if n_valid == 0 or x.shape[1] < 16:
        return empty_candidates_df()

    valid_idx = np.flatnonzero(valid)
    x_valid = x[valid_idx]
    valid_names = [names[i] for i in valid_idx]

    sign_maps, x_hf, iso_map = _compute_sign_maps(x_valid, fs, cfg)
    cont_signs = ("wavelet", "tkeo", "amp_slope", "broadband")
    combined = _combine_signs(sign_maps, cont_signs, cfg.sign_weights())

    i_start = int(round((tmin - pad_lo) * fs))
    i_stop = min(int(round((tmax - pad_lo) * fs)), combined.shape[1])
    if i_stop <= i_start:
        return empty_candidates_df()

    max_env = combined.max(axis=0)
    min_dist = max(int(round(cfg.merge_window_sec * fs)), 1)
    peaks, _ = signal.find_peaks(max_env, height=cfg.floor_score, distance=min_dist)
    peaks = peaks[(peaks >= i_start) & (peaks < i_stop)]
    if len(peaks) == 0:
        return empty_candidates_df()

    shafts = [shaft_of(c) for c in valid_names]
    rows: list[dict] = []
    for p in peaks:
        feats = _extract_peak_features(
            int(p), x_valid, x_hf, iso_map, sign_maps, combined, valid_names, shafts, fs, cfg
        )
        ev_channels = feats.pop("det_channels")
        peak_sec = pad_lo + float(p) / fs
        onset_sec = min(max(peak_sec - cfg.window_sec / 2.0, 0.0), max(recording.duration_sec - cfg.window_sec, 0.0))
        row = {
            "event_id": make_event_id(recording.recording_id, peak_sec),
            "subject_id": recording.subject_id,
            "onset_sec": round(onset_sec, 4),
            "duration_sec": float(cfg.window_sec),
            "channels": ev_channels,
            "confidence_score": 0.0,
            "description": "",
            "peak_sec": round(peak_sec, 4),
            **feats,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return rescore_candidates(df, cfg, apply_filters=False)


def score_events(
    recording: Recording,
    events_df: pd.DataFrame,
    cfg: DetectorConfig | None = None,
    *,
    eval_half_sec: float = 0.25,
    channels: list[str] | None = None,
) -> pd.DataFrame:
    """Evaluate the v3 detector on an existing event table (e.g. BIDS expert annotations).

    Never drops events regardless of ``confidence_threshold`` or ``min_channels``. Each event's
    original ``event_id``, ``onset_sec``, ``duration_sec``, and ``channels`` are preserved while
    populating its real detector confidence score and per-sign features (allowing instant live
    re-scoring via ``rescore_candidates(..., apply_filters=False, preserve_event_bounds=True)``).
    """
    if events_df.empty:
        return events_df.copy()

    cfg = cfg or DetectorConfig()
    out_rows: dict[int, dict] = {}
    centers = (events_df["onset_sec"].to_numpy(dtype=np.float64) + events_df["duration_sec"].to_numpy(dtype=np.float64) / 2.0)

    # Group events by chunk so each 30 s chunk is preprocessed & sign-mapped only once.
    chunk_groups: dict[int, list[int]] = {}
    for row_idx, tc in enumerate(centers):
        cid = int(max(0.0, tc) // cfg.chunk_sec)
        chunk_groups.setdefault(cid, []).append(row_idx)

    cont_signs = ("wavelet", "tkeo", "amp_slope", "broadband")
    for cid, indices in sorted(chunk_groups.items()):
        tmin = cid * cfg.chunk_sec
        tmax = min((cid + 1) * cfg.chunk_sec, float(recording.duration_sec))
        pad_lo = max(0.0, tmin - cfg.margin_sec)
        pad_hi = min(float(recording.duration_sec), tmax + cfg.margin_sec)
        _, raw, ch_names = recording.get_window(pad_lo, pad_hi, channels=channels)
        x, names, fs, valid = _preprocess_chunk(raw, ch_names, recording.sfreq, cfg, recording.line_freq)
        n_valid = int(valid.sum())
        if n_valid == 0 or x.shape[1] < 16:
            for row_idx in indices:
                ev = events_df.iloc[row_idx]
                out_rows[row_idx] = {
                    **ev.to_dict(),
                    "source_description": str(ev.get("description", "")),
                    "confidence_score": 0.0,
                    "peak_sec": float(centers[row_idx]),
                    "base_score": 0.0,
                    "s1_score": 0.0,
                    "s2_score": 0.0,
                    "s_same_shaft": 0.0,
                    "n_channels": 0,
                    "n_valid_channels": 0,
                    "n_same_shaft": 0,
                    "global_artifact": False,
                    **{f"sign_{s}": 0.0 for s in SIGN_NAMES},
                }
            continue

        valid_idx = np.flatnonzero(valid)
        x_valid = x[valid_idx]
        valid_names = [names[i] for i in valid_idx]
        shafts = [shaft_of(c) for c in valid_names]
        sign_maps, x_hf, iso_map = _compute_sign_maps(x_valid, fs, cfg)
        combined = _combine_signs(sign_maps, cont_signs, cfg.sign_weights())
        max_env = combined.max(axis=0)
        eval_half = max(int(round(eval_half_sec * fs)), 1)

        for row_idx in indices:
            ev = events_df.iloc[row_idx]
            tc = float(centers[row_idx])
            center_i = int(round((tc - pad_lo) * fs))
            lo_i = max(0, center_i - eval_half)
            hi_i = min(combined.shape[1], center_i + eval_half + 1)
            if hi_i <= lo_i:
                p = int(np.clip(center_i, 0, combined.shape[1] - 1))
            else:
                p = lo_i + int(np.argmax(max_env[lo_i:hi_i]))

            feats = _extract_peak_features(
                p, x_valid, x_hf, iso_map, sign_maps, combined, valid_names, shafts, fs, cfg
            )
            feats.pop("det_channels", None)
            out_rows[row_idx] = {
                "event_id": str(ev["event_id"]),
                "subject_id": str(ev["subject_id"]),
                "onset_sec": float(ev["onset_sec"]),
                "duration_sec": float(ev["duration_sec"]),
                "channels": list(ev["channels"]),
                "confidence_score": 0.0,
                "description": "",
                "source_description": str(ev.get("description", "")),
                "peak_sec": round(pad_lo + float(p) / fs, 4),
                **feats,
            }

    scored_df = pd.DataFrame([out_rows[i] for i in range(len(events_df))])
    return rescore_candidates(scored_df, cfg, apply_filters=False, preserve_event_bounds=True)


RAW_CANDIDATE_COLUMNS = [
    "event_id",
    "subject_id",
    "onset_sec",
    "duration_sec",
    "channels",
    "confidence_score",
    "description",
    "peak_sec",
    "base_score",
    "s1_score",
    "s2_score",
    "s_same_shaft",
    "n_channels",
    "n_valid_channels",
    "n_same_shaft",
    "global_artifact",
    *(f"sign_{s}" for s in SIGN_NAMES),
]


def empty_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(columns=RAW_CANDIDATE_COLUMNS)


def deduplicate_candidates(df: pd.DataFrame, merge_window_sec: float = 0.20) -> pd.DataFrame:
    """Remove duplicate detections near chunk boundaries, keeping the higher base_score event."""
    if df.empty or len(df) <= 1:
        return df.reset_index(drop=True)
    df = df.sort_values("peak_sec", kind="stable").reset_index(drop=True)
    peaks = df["peak_sec"].to_numpy(dtype=np.float64)
    scores = df["base_score"].to_numpy(dtype=np.float64)
    keep: list[int] = [0]
    for i in range(1, len(df)):
        if peaks[i] - peaks[keep[-1]] < merge_window_sec:
            if scores[i] > scores[keep[-1]]:
                keep[-1] = i
        else:
            keep.append(i)
    return df.iloc[keep].reset_index(drop=True)


def rescore_candidates(
    raw_df: pd.DataFrame,
    cfg: DetectorConfig,
    *,
    apply_filters: bool = True,
    preserve_event_bounds: bool = False,
) -> pd.DataFrame:
    """Recompute calibrated confidence scores from cached per-sign & spatial stats and apply filters.

    Combines active energy signs, continuous multi-channel consensus, N-channel extreme-value
    adjustment, geometric energy-x-transient gating, same-shaft / channel-count multipliers, and
    logistic score calibration in milliseconds.
    """
    if raw_df.empty:
        return empty_candidates_df()

    df = raw_df.copy()
    active = [s for s in cfg.active_signs if f"sign_{s}" in df.columns]
    weights = cfg.sign_weights()

    energy_active = [s for s in active if s != "transient"]
    has_transient = "transient" in active

    if energy_active:
        one_minus = np.ones(len(df), dtype=np.float64)
        sum_s = np.zeros(len(df), dtype=np.float64)
        for s in energy_active:
            v = df[f"sign_{s}"].to_numpy(dtype=np.float64)
            one_minus *= 1.0 - float(weights.get(s, 0.85)) * v
            sum_s += v
        energy_score = np.clip(0.45 * (1.0 - one_minus) + 0.55 * (sum_s / len(energy_active)), 0.0, 1.0)
    else:
        energy_score = np.zeros(len(df), dtype=np.float64)

    n_chs = df["n_channels"].to_numpy(dtype=int)
    n_valids = df["n_valid_channels"].to_numpy(dtype=int)
    n_same = df["n_same_shaft"].to_numpy(dtype=int) if "n_same_shaft" in df.columns else n_chs

    if cfg.use_multichannel_factor and {"s1_score", "s2_score", "s_same_shaft"} <= set(df.columns):
        s1 = df["s1_score"].to_numpy(dtype=np.float64)
        s2 = df["s2_score"].to_numpy(dtype=np.float64)
        s_sh = df["s_same_shaft"].to_numpy(dtype=np.float64)
        mc_strength = np.clip(0.55 * s1 + 0.30 * s2 + 0.15 * s_sh, 0.0, 1.0)
        energy_score = 0.65 * energy_score + 0.35 * mc_strength

    # N-channel extreme-value adjustment: compensates for multiple-comparisons noise inflation on 50-86 ch arrays.
    if cfg.n_channel_penalty_k > 0:
        n_adj = cfg.n_channel_penalty_k * np.log(np.maximum(n_valids / float(cfg.n_channel_ref), 1.0))
        energy_score = np.clip(energy_score - n_adj, 0.01, 1.0)

    if has_transient:
        trans = np.clip(df["sign_transient"].to_numpy(dtype=np.float64), 0.01, 1.0)
        if energy_active:
            # Geometric-arithmetic fusion: penalizes events lacking EITHER spike energy OR transient morphology.
            fused = 0.55 * np.sqrt(energy_score * trans) + 0.45 * (0.60 * energy_score + 0.40 * trans)
        else:
            fused = trans
    else:
        fused = energy_score

    factors = np.array(
        [
            channel_count_factor(
                int(nc),
                int(nv),
                int(ns),
                use_factor=cfg.use_multichannel_factor,
                single_channel_factor=cfg.single_channel_factor,
                same_shaft_min_array=cfg.same_shaft_min_array,
                cross_shaft_only_factor=cfg.cross_shaft_only_factor,
                global_artifact_min_channels=cfg.global_artifact_min_channels,
                global_artifact_frac=cfg.global_artifact_frac,
                global_artifact_penalty=cfg.global_artifact_penalty,
            )
            for nc, nv, ns in zip(n_chs, n_valids, n_same)
        ],
        dtype=np.float64,
    )
    raw_conf = np.clip(fused * factors, 0.0, 1.0)
    conf = np.asarray(_sigmoid(cfg.cal_slope * (raw_conf - cfg.cal_center)), dtype=np.float64)
    conf = np.clip(conf, 0.0, 1.0)

    df["base_score"] = np.round(raw_conf, 4)
    df["confidence_score"] = np.round(conf, 3)

    if "peak_sec" in df.columns and not preserve_event_bounds:
        df["duration_sec"] = float(cfg.window_sec)
        df["onset_sec"] = np.round(np.maximum(df["peak_sec"].to_numpy(dtype=np.float64) - cfg.window_sec / 2.0, 0.0), 4)

    df["description"] = [_format_description(r, active) for r in df.to_dict("records")]

    if apply_filters:
        mask = (df["confidence_score"] >= cfg.confidence_threshold) & (df["n_channels"] >= cfg.min_channels)
        df = df.loc[mask]

    return df.sort_values("onset_sec", kind="stable").reset_index(drop=True)


def scan_range(
    recording: Recording,
    tmin: float = 0.0,
    tmax: float | None = None,
    cfg: DetectorConfig | None = None,
    channels: list[str] | None = None,
    progress_cb: Callable[[float, float], None] | None = None,
) -> pd.DataFrame:
    """Scan ``[tmin, tmax)`` chunk-by-chunk and return deduplicated raw permissive candidates."""
    cfg = cfg or DetectorConfig()
    tmin = max(0.0, float(tmin))
    tmax = float(recording.duration_sec) if tmax is None else min(float(recording.duration_sec), float(tmax))
    if tmax <= tmin:
        return empty_candidates_df()

    parts: list[pd.DataFrame] = []
    cursor = tmin
    while cursor < tmax:
        nxt = min(cursor + cfg.chunk_sec, tmax)
        part = scan_chunk(recording, cursor, nxt, cfg=cfg, channels=channels)
        if not part.empty:
            parts.append(part)
        cursor = nxt
        if progress_cb is not None:
            progress_cb(cursor - tmin, tmax - tmin)

    if not parts:
        return empty_candidates_df()
    combined = pd.concat(parts, ignore_index=True)
    return deduplicate_candidates(combined, merge_window_sec=cfg.merge_window_sec)
