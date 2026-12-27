"""Faithful reproduction of the Falach et al. (2024) feature-based LightGBM IED pipeline.

Reference:
    Falach, R. et al. "Annotated interictal discharges in intracranial EEG sleep data and
    related machine learning detection scheme." Scientific Data 11, 1354 (2024).
    Reference implementation: https://github.com/NirLab-TAU/iEEG_ied_detection

Pipeline summary:
    1. Monopolar scalp-referenced iEEG channels at 1000 Hz (resampled + 0.1-499 Hz bandpassed
       + 50/60 Hz notched automatically if sfreq != 1000 Hz or ``apply_filters=True``).
    2. Per-channel Z-score normalization and non-overlapping 250 ms (250-sample) epoching,
       excluding the trailing 1 s (matching ``final_pipeline.ipynb``).
    3. Exact 14 features from Fig. 3D: 12 epoch features (``ptp_amp``, ``samp_entropy``,
       ``kurtosis``, ``hjorth_mobility``, ``hjorth_complexity``, and 7 DWT Teager-Kaiser
       energy features via ``mne-features``) + 2 channel features (``chan_ptp``, ``chan_kurt``).
    4. Default ``lightgbm.LGBMClassifier`` trained on 1:1 randomly under-sampled epochs from
       IED-bearing channels, with exact TreeSHAP attribution via ``pred_contrib=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import antropy as ant
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.stats as sp_stats
from mne_features.feature_extraction import extract_features
from scipy import signal

from ied_detector.data_loader import Recording
from ied_detector.signal_utils import bandpass, is_bipolar_name, notch

# Exact 14 features from Falach et al. (2024) Fig. 3D & final_pipeline.ipynb Cell 8
FALACH_FEATURES: tuple[str, ...] = (
    "teager_kaiser_energy_1_std",
    "teager_kaiser_energy_2_std",
    "chan_ptp",
    "ptp_amp",
    "hjorth_mobility",
    "hjorth_complexity",
    "teager_kaiser_energy_3_std",
    "chan_kurt",
    "teager_kaiser_energy_5_mean",
    "teager_kaiser_energy_0_std",
    "kurtosis",
    "teager_kaiser_energy_1_mean",
    "teager_kaiser_energy_5_std",
    "samp_entropy",
)

FALACH_DISPLAY_NAMES: dict[str, str] = {
    "teager_kaiser_energy_1_std": "kaiser 1 std",
    "teager_kaiser_energy_2_std": "kaiser 2 std",
    "chan_ptp": "channel ptp",
    "ptp_amp": "ptp amp",
    "hjorth_mobility": "hjorth mobility",
    "hjorth_complexity": "hjorth complexity",
    "teager_kaiser_energy_3_std": "kaiser 3 std",
    "chan_kurt": "channel kurt",
    "teager_kaiser_energy_5_mean": "kaiser 5 mean",
    "teager_kaiser_energy_0_std": "kaiser 0 std",
    "kurtosis": "kurtosis",
    "teager_kaiser_energy_1_mean": "kaiser 1 mean",
    "teager_kaiser_energy_5_std": "kaiser 5 std",
    "samp_entropy": "entropy",
}


@dataclass(frozen=True)
class FalachConfig:
    """Configuration for Falach et al. (2024) preprocessing and epoching."""

    target_sfreq: float = 1000.0
    window_sec: float = 0.25
    drop_last_sec: float = 1.0
    # Pre-conditioned 1000 Hz BIDS EDFs are already filtered/notched; set True for raw recordings.
    apply_filters: bool = False
    bandpass_low: float = 0.1
    bandpass_high: float = 499.0
    line_freq: float | None = None
    n_jobs: int = 4


def load_bids_channel_onsets(bids_root: Path, subject_id: str) -> dict[str, list[float]]:
    """Load per-channel expert IED onset timestamps (s) from ``derivatives/*_events_interpretation.tsv``.

    Matches ``onset_per_chan(subj)`` in ``NirLab-TAU/iEEG_ied_detection/final_pipeline.ipynb``.
    """
    tsv_path = Path(bids_root) / "derivatives" / f"{subject_id}_task-sleep_events_interpretation.tsv"
    if not tsv_path.exists():
        matches = sorted((Path(bids_root) / "derivatives").glob(f"{subject_id}*_events_interpretation.tsv"))
        if not matches:
            return {}
        tsv_path = matches[0]

    tags_df = pd.read_csv(tsv_path, sep="\t")
    result: dict[str, list[float]] = {}
    for _, row in tags_df.iterrows():
        onset = float(row["time_in_sec"])
        chans_val = row.get("chans", "")
        if pd.isna(chans_val):
            continue
        for ch in str(chans_val).split(" "):
            ch = ch.strip()
            if ch:
                result.setdefault(ch, []).append(onset)
    return result


def _condition_signal_1khz(
    data: np.ndarray,
    sfreq: float,
    cfg: FalachConfig,
    recording_line_freq: float | None = None,
) -> tuple[np.ndarray, float]:
    """Resample to 1000 Hz and optionally apply 0.1-499 Hz bandpass + 50/60 Hz notch."""
    x = np.asarray(data, dtype=np.float64)
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    need_resample = abs(float(sfreq) - cfg.target_sfreq) > 1e-3
    fs = float(sfreq)
    if need_resample:
        from fractions import Fraction

        frac = Fraction(cfg.target_sfreq / fs).limit_denominator(1024)
        x = signal.resample_poly(x, frac.numerator, frac.denominator, axis=-1)
        fs = cfg.target_sfreq

    if cfg.apply_filters or need_resample:
        hi = min(cfg.bandpass_high, 0.495 * fs)
        x = bandpass(x, fs, l_freq=cfg.bandpass_low, h_freq=hi, order=4)
        lf = cfg.line_freq if cfg.line_freq is not None else (recording_line_freq or 50.0)
        if lf and 0 < lf < fs / 2.0:
            x = notch(x, fs, freq=lf, harmonics=True)

    return x, fs


def extract_channel_epochs_features(
    chan_signal: np.ndarray,
    sfreq: float,
    subject_id: str,
    chan_name: str,
    cfg: FalachConfig | None = None,
    *,
    onsets_sec: Sequence[float] | None = None,
    is_ied_channel: bool = False,
) -> pd.DataFrame:
    """Extract all 14 Falach et al. features across non-overlapping 250 ms epochs of one channel."""
    cfg = cfg or FalachConfig()
    win = int(round(cfg.window_sec * sfreq))
    drop = int(round(cfg.drop_last_sec * sfreq))
    x = np.asarray(chan_signal, dtype=np.float64).ravel()
    if len(x) <= drop + win:
        return pd.DataFrame()

    std = float(np.std(x))
    mean = float(np.mean(x))
    if not np.isfinite(std) or std <= 1e-12:
        x_norm = np.zeros_like(x)
    else:
        x_norm = (x - mean) / std

    stop = min(len(x_norm) - drop, len(x_norm) - win + 1)
    if stop <= 0:
        return pd.DataFrame()
    starts = range(0, stop, win)
    n_ep = len(starts)
    if n_ep == 0:
        return pd.DataFrame()

    epochs = np.empty((n_ep, win), dtype=np.float64)
    for k, i in enumerate(starts):
        epochs[k] = x_norm[i : i + win]

    # Exact feature calls from final_pipeline.ipynb Cell 2
    mobility, complexity = ant.hjorth_params(epochs, axis=1)
    kurt = sp_stats.kurtosis(epochs, axis=1)
    ptp_amp = np.ptp(epochs, axis=1)
    samp_ent = np.array([ant.sample_entropy(ep) for ep in epochs], dtype=np.float64)

    # mne-features teager_kaiser_energy on shape (n_epochs, 1, n_times)
    x_tk = extract_features(
        epochs[:, np.newaxis, :],
        sfreq,
        ["teager_kaiser_energy"],
        return_as_df=True,
    )
    x_tk.columns = [f"{a}_{b.replace('ch0_', '')}" for a, b in x_tk.columns]

    chan_ptp = float(np.ptp(x_norm))
    chan_kurt = float(sp_stats.kurtosis(x_norm))

    labels = np.zeros(n_ep, dtype=np.int8)
    if onsets_sec:
        for onset in onsets_sec:
            ep_idx = int(float(onset) // cfg.window_sec)
            if 0 <= ep_idx < n_ep:
                labels[ep_idx] = 1

    feat_df = pd.DataFrame(
        {
            "subject_id": subject_id,
            "chan_name": chan_name,
            "epoch_id": np.arange(n_ep, dtype=np.int32),
            "onset_sec": np.arange(n_ep, dtype=np.float64) * cfg.window_sec,
            "is_ied_channel": bool(is_ied_channel),
            "label": labels,
            "kurtosis": np.nan_to_num(kurt, nan=0.0, posinf=0.0, neginf=0.0),
            "hjorth_mobility": np.nan_to_num(mobility, nan=0.0, posinf=0.0, neginf=0.0),
            "hjorth_complexity": np.nan_to_num(complexity, nan=0.0, posinf=0.0, neginf=0.0),
            "ptp_amp": np.nan_to_num(ptp_amp, nan=0.0, posinf=0.0, neginf=0.0),
            "samp_entropy": np.nan_to_num(samp_ent, nan=0.0, posinf=0.0, neginf=0.0),
            "chan_ptp": chan_ptp,
            "chan_kurt": chan_kurt if np.isfinite(chan_kurt) else 0.0,
        }
    )
    x_tk = x_tk.reset_index(drop=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out = pd.concat([feat_df, x_tk], axis=1)
    # Keep metadata + the exact 14 Falach features (compact cache)
    keep_cols = [
        "subject_id",
        "chan_name",
        "epoch_id",
        "onset_sec",
        "is_ied_channel",
        "label",
        *FALACH_FEATURES,
    ]
    return out[keep_cols]


def extract_subject_features(
    rec: Recording,
    bids_root: Path | None = None,
    cfg: FalachConfig | None = None,
    *,
    all_monopolar: bool = True,
) -> pd.DataFrame:
    """Extract Falach et al. 14-feature epoch table for a single BIDS recording.

    Strictly selects monopolar scalp-referenced channels (excluding pre-computed bipolar pairs).
    When ``all_monopolar=True``, extracts every monopolar channel and marks ``is_ied_channel``
    so both paper-faithful IED-channel evaluation and full-recording evaluation reuse one cache.
    """
    cfg = cfg or FalachConfig()
    chans_onsets = load_bids_channel_onsets(bids_root, rec.subject_id) if bids_root is not None else {}

    mono_chs = [c for c in rec.ch_names if not is_bipolar_name(c)]
    if not all_monopolar:
        target_chs = [c for c in mono_chs if c in chans_onsets]
    else:
        target_chs = mono_chs

    if not target_chs:
        return pd.DataFrame()

    _, raw_data, loaded_names = rec.get_window(0.0, rec.duration_sec, channels=target_chs)
    x_all, fs = _condition_signal_1khz(raw_data, rec.sfreq, cfg, rec.line_freq)

    parts: list[pd.DataFrame] = []
    for idx, ch in enumerate(loaded_names):
        onsets = chans_onsets.get(ch)
        part = extract_channel_epochs_features(
            x_all[idx],
            fs,
            rec.subject_id,
            ch,
            cfg=cfg,
            onsets_sec=onsets,
            is_ied_channel=(ch in chans_onsets),
        )
        if not part.empty:
            parts.append(part)

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def random_undersample_1to1(df: pd.DataFrame, label_col: str = "label", random_state: int = 42) -> pd.DataFrame:
    """Randomly under-sample negative epochs (label==0) to exact 1:1 parity with positive epochs."""
    pos_idx = df.index[df[label_col].to_numpy() == 1].to_numpy()
    neg_idx = df.index[df[label_col].to_numpy() == 0].to_numpy()
    n_pos = len(pos_idx)
    if n_pos == 0 or len(neg_idx) == 0:
        return df.copy()
    rng = np.random.RandomState(random_state)
    n_take = min(n_pos, len(neg_idx))
    chosen_neg = rng.choice(neg_idx, size=n_take, replace=False)
    sel = np.sort(np.concatenate([pos_idx, chosen_neg]))
    return df.loc[sel].reset_index(drop=True)


def make_falach_lgbm(random_state: int | None = 42, n_jobs: int = 4) -> lgb.LGBMClassifier:
    """Default ``LGBMClassifier`` matching ``final_pipeline.ipynb`` (only silencing stdout)."""
    return lgb.LGBMClassifier(random_state=random_state, n_jobs=n_jobs, verbosity=-1)


FALACH_VARIANT_1TO1 = "falach_1to1"
FALACH_VARIANT_UNBAL_REG = "falach_unbal_reg"
FALACH_VARIANTS: tuple[str, ...] = (FALACH_VARIANT_1TO1, FALACH_VARIANT_UNBAL_REG)


def make_falach_lgbm_unbalanced_stable(random_state: int = 42, n_jobs: int = 4) -> lgb.LGBMClassifier:
    """Imbalance-stable regularized LightGBM for 0.62% prevalence full-montage training."""
    return lgb.LGBMClassifier(
        learning_rate=0.05,
        n_estimators=200,
        num_leaves=31,
        min_child_samples=100,
        min_child_weight=1.0,
        reg_lambda=5.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=-1,
    )


def _undersample_1to1_indices(y: np.ndarray, random_state: int = 42) -> np.ndarray:
    """1:1 undersampling using ``imblearn.RandomUnderSampler`` if installed, else NumPy."""
    try:
        from imblearn.under_sampling import RandomUnderSampler

        rus = RandomUnderSampler(random_state=random_state)
        idx = np.arange(len(y)).reshape(-1, 1)
        idx_res, _ = rus.fit_resample(idx, y)
        return idx_res.ravel()
    except ImportError:
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            return np.arange(len(y))
        rng = np.random.RandomState(random_state)
        chosen_neg = rng.choice(neg_idx, size=min(len(pos_idx), len(neg_idx)), replace=False)
        return np.sort(np.concatenate([pos_idx, chosen_neg]))


def get_or_train_falach_booster(
    variant: str,
    *,
    cache_dir: Path = Path(".cache"),
    exclude_subject: str | None = None,
    random_state: int = 42,
    n_jobs: int = 4,
) -> tuple[lgb.Booster, str]:
    """Load or train a cached LightGBM booster for ``falach_1to1`` or ``falach_unbal_reg``.

    When ``exclude_subject`` matches a BIDS training subject, trains a leak-free LOSO model
    holding out that subject. Returns ``(booster, training_scope_note)``.
    """
    if variant not in FALACH_VARIANTS:
        raise ValueError(f"Unknown Falach variant {variant!r}; expected one of {FALACH_VARIANTS}")

    cache_dir = Path(cache_dir)
    models_dir = cache_dir / "falach_models"
    bids_cache = cache_dir / "falach_bids_all_monopolar.parquet"

    # Determine whether exclude_subject is actually one of the BIDS training subjects
    tag = "all"
    scope_note = "trained on all 25 BIDS subjects"
    if exclude_subject:
        if (models_dir / f"{variant}__{exclude_subject}.txt").exists():
            tag = exclude_subject
            scope_note = f"LOSO model (trained on 24 BIDS subjects, excluding {exclude_subject})"
        elif bids_cache.exists():
            subjs_in_cache = set(pd.read_parquet(bids_cache, columns=["subject_id"])["subject_id"].unique())
            if exclude_subject in subjs_in_cache:
                tag = exclude_subject
                scope_note = f"LOSO model (trained on 24 BIDS subjects, excluding {exclude_subject})"

    model_path = models_dir / f"{variant}__{tag}.txt"
    if model_path.exists():
        # Read via Python UTF-8 I/O + model_str= (LightGBM C++ fopen fails on non-ASCII Windows paths).
        return lgb.Booster(model_str=model_path.read_text(encoding="utf-8")), scope_note

    if not bids_cache.exists():
        raise FileNotFoundError(
            f"Missing BIDS feature cache `{bids_cache}`. "
            "Run `.venv/Scripts/python.exe scripts/eval_falach_bids.py` once to build it."
        )

    df = pd.read_parquet(bids_cache)
    if tag != "all":
        df = df.loc[df["subject_id"] != tag]

    feat_cols = list(FALACH_FEATURES)
    if variant == FALACH_VARIANT_1TO1:
        ied_df = df.loc[df["is_ied_channel"]].reset_index(drop=True)
        y_ied = ied_df["label"].to_numpy(dtype=int)
        sel = _undersample_1to1_indices(y_ied, random_state=random_state)
        model = make_falach_lgbm(random_state=None, n_jobs=n_jobs)
        model.fit(ied_df.iloc[sel][feat_cols], y_ied[sel])
    else:
        y_all = df["label"].to_numpy(dtype=int)
        model = make_falach_lgbm_unbalanced_stable(random_state=random_state, n_jobs=n_jobs)
        model.fit(df[feat_cols], y_all)

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path.write_text(model.booster_.model_to_string(), encoding="utf-8")
    return model.booster_, scope_note


def empty_falach_epoch_df() -> pd.DataFrame:
    """Empty per-channel 250 ms epoch probability table."""
    return pd.DataFrame(columns=["epoch_id", "onset_sec", "chan_name", "prob"])


def score_falach_chunk(
    recording: Recording,
    tmin: float,
    tmax: float,
    booster: lgb.Booster,
    *,
    cfg: FalachConfig | None = None,
    bids_cache_path: Path | None = None,
    batch_channels: int = 16,
) -> pd.DataFrame:
    """Score monopolar 250 ms epochs in ``[tmin, tmax]`` with a Falach LightGBM booster.

    Uses the pre-extracted BIDS parquet cache automatically when ``recording.subject_id`` matches
    an entry in ``bids_cache_path`` (scoring in ~30 ms). Otherwise extracts the 14 features live
    from the signal in channel batches so peak RAM stays low on 4096 Hz recordings.
    """
    cfg = cfg or FalachConfig()
    tmin = max(0.0, float(tmin))
    tmax = min(float(recording.duration_sec), float(tmax))
    if tmax - tmin < cfg.window_sec:
        return empty_falach_epoch_df()

    mono_chs = [c for c in recording.ch_names if not is_bipolar_name(c)]
    target_chs = mono_chs if mono_chs else list(recording.ch_names)
    if not target_chs:
        return empty_falach_epoch_df()

    # Fast path: reuse pre-extracted BIDS features when available for this exact subject & channel set
    if bids_cache_path is not None and Path(bids_cache_path).exists():
        try:
            cached = pd.read_parquet(
                bids_cache_path,
                filters=[("subject_id", "==", recording.subject_id)],
            )
            if not cached.empty and set(target_chs) <= set(cached["chan_name"].unique()):
                sub = cached.loc[
                    cached["chan_name"].isin(target_chs)
                    & (cached["onset_sec"] >= tmin - 1e-6)
                    & (cached["onset_sec"] < tmax - 1e-6)
                ]
                if not sub.empty:
                    probs = np.asarray(booster.predict(sub[list(FALACH_FEATURES)]), dtype=np.float32)
                    return pd.DataFrame(
                        {
                            "epoch_id": sub["epoch_id"].to_numpy(dtype=np.int32),
                            "onset_sec": sub["onset_sec"].to_numpy(dtype=np.float64),
                            "chan_name": sub["chan_name"].astype(str).to_numpy(),
                            "prob": probs,
                        }
                    )
        except Exception:  # noqa: BLE001 - fall back to live extraction on any cache mismatch
            pass

    # Live extraction path (Rambam, synthetic, or uncached recordings)
    at_rec_end = tmax >= float(recording.duration_sec) - 1e-3
    chunk_drop = cfg.drop_last_sec if at_rec_end and (tmax - tmin) > (cfg.drop_last_sec + cfg.window_sec) else 0.0
    chunk_cfg = FalachConfig(
        target_sfreq=cfg.target_sfreq,
        window_sec=cfg.window_sec,
        drop_last_sec=chunk_drop,
        apply_filters=cfg.apply_filters,
        bandpass_low=cfg.bandpass_low,
        bandpass_high=cfg.bandpass_high,
        line_freq=cfg.line_freq,
        n_jobs=cfg.n_jobs,
    )
    parts: list[pd.DataFrame] = []
    for start_i in range(0, len(target_chs), max(1, batch_channels)):
        batch = target_chs[start_i : start_i + max(1, batch_channels)]
        _, raw_data, loaded_names = recording.get_window(tmin, tmax, channels=batch)
        if raw_data.size == 0:
            continue
        x_cond, fs = _condition_signal_1khz(raw_data, recording.sfreq, chunk_cfg, recording.line_freq)
        for idx, ch in enumerate(loaded_names):
            feat = extract_channel_epochs_features(
                x_cond[idx], fs, recording.subject_id, ch, cfg=chunk_cfg, onsets_sec=None, is_ied_channel=False
            )
            if feat.empty:
                continue
            abs_onset = tmin + feat["onset_sec"].to_numpy(dtype=np.float64)
            feat["onset_sec"] = abs_onset
            feat["epoch_id"] = np.round(abs_onset / cfg.window_sec).astype(np.int32)
            probs = np.asarray(booster.predict(feat[list(FALACH_FEATURES)]), dtype=np.float32)
            parts.append(
                pd.DataFrame(
                    {
                        "epoch_id": feat["epoch_id"].to_numpy(dtype=np.int32),
                        "onset_sec": abs_onset,
                        "chan_name": ch,
                        "prob": probs,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True) if parts else empty_falach_epoch_df()


def falach_epochs_to_candidates(
    epoch_df: pd.DataFrame,
    *,
    recording_id: str,
    subject_id: str,
    threshold: float,
    window_sec: float = 0.2,
    merge_window_sec: float = 0.20,
    epoch_window_sec: float = 0.25,
    duration_limit_sec: float | None = None,
    variant_label: str = "Falach LGBM",
    id_prefix: str = "falach",
) -> pd.DataFrame:
    """Convert cached per-channel epoch probabilities into GUI-ready candidate events (<15 ms)."""
    cols = [
        "event_id",
        "subject_id",
        "onset_sec",
        "duration_sec",
        "channels",
        "channel_scores",
        "n_channels",
        "confidence_score",
        "description",
    ]
    if epoch_df.empty:
        return pd.DataFrame(columns=cols)

    above = epoch_df.loc[epoch_df["prob"] >= float(threshold)]
    if above.empty:
        return pd.DataFrame(columns=cols)

    # Sort descending by probability within each epoch_id so top channels come first
    above_sorted = above.sort_values(["epoch_id", "prob"], ascending=[True, False], kind="mergesort")
    grouped_rows: list[dict] = []
    for ep_id, grp in above_sorted.groupby("epoch_id", sort=True):
        ch_list = grp["chan_name"].astype(str).tolist()
        p_list = grp["prob"].to_numpy(dtype=np.float64)
        max_p = float(p_list[0])
        bin_onset = float(grp["onset_sec"].iloc[0])
        peak_sec = bin_onset + 0.5 * epoch_window_sec
        ch_scores = {ch: round(float(p), 4) for ch, p in zip(ch_list, p_list)}
        grouped_rows.append(
            {
                "epoch_id": int(ep_id),
                "peak_sec": peak_sec,
                "confidence_score": round(max_p, 4),
                "channels": ch_list,
                "channel_scores": ch_scores,
                "n_channels": len(ch_list),
            }
        )

    if len(grouped_rows) > 1 and merge_window_sec > 0:
        kept: list[dict] = [grouped_rows[0]]
        for item in grouped_rows[1:]:
            if item["peak_sec"] - kept[-1]["peak_sec"] < merge_window_sec:
                if item["confidence_score"] > kept[-1]["confidence_score"]:
                    kept[-1] = item
            else:
                kept.append(item)
        grouped_rows = kept

    max_start = max(float(duration_limit_sec) - float(window_sec), 0.0) if duration_limit_sec is not None else None
    out_rows: list[dict] = []
    for item in grouped_rows:
        onset = max(0.0, item["peak_sec"] - 0.5 * float(window_sec))
        if max_start is not None:
            onset = min(onset, max_start)
        top_chs = ", ".join(item["channels"][:4])
        extra = f" +{item['n_channels'] - 4}" if item["n_channels"] > 4 else ""
        out_rows.append(
            {
                "event_id": f"{recording_id}-{id_prefix}-e{item['epoch_id']:06d}",
                "subject_id": subject_id,
                "onset_sec": round(onset, 4),
                "duration_sec": float(window_sec),
                "channels": item["channels"],
                "channel_scores": item["channel_scores"],
                "n_channels": item["n_channels"],
                "confidence_score": item["confidence_score"],
                "description": f"{variant_label} · p={item['confidence_score']:.3f} · {item['n_channels']} ch ({top_chs}{extra})",
            }
        )
    return pd.DataFrame(out_rows, columns=cols).sort_values("onset_sec", kind="stable").reset_index(drop=True)


def compute_treeshap_importance(model: lgb.LGBMClassifier, X: pd.DataFrame) -> pd.Series:
    """Exact TreeSHAP importance (sum of |SHAP| across samples, matching Fig. 3D)."""
    contrib = np.asarray(model.predict(X, pred_contrib=True), dtype=np.float64)
    # Last column is the expected value bias term
    shap_vals = contrib[:, :-1]
    return pd.Series(np.sum(np.abs(shap_vals), axis=0), index=list(X.columns))


def aggregate_subject_epochs_to_events(
    subj_df: pd.DataFrame,
    prob_col: str = "prob",
    threshold: float = 0.50,
    *,
    merge_window_sec: float = 0.20,
    window_sec: float = 0.25,
) -> pd.DataFrame:
    """Aggregate per-channel 250 ms epoch probabilities into deduplicated multi-channel events.

    For each 250 ms epoch bin ``k``, takes the maximum probability across all channels and the
    set of channels crossing ``threshold``, placing the event peak at bin center
    ``(k + 0.5) * window_sec``. Adjacent events closer than ``merge_window_sec`` are merged by
    retaining the higher-probability peak.
    """
    if subj_df.empty:
        return pd.DataFrame(columns=["onset_sec", "peak_sec", "confidence_score", "n_channels"])

    above = subj_df.loc[subj_df[prob_col] >= threshold]
    if above.empty:
        return pd.DataFrame(columns=["onset_sec", "peak_sec", "confidence_score", "n_channels"])

    grouped = (
        above.groupby("epoch_id", sort=True)
        .agg(
            onset_sec=("onset_sec", "first"),
            confidence_score=(prob_col, "max"),
            n_channels=(prob_col, "size"),
        )
        .reset_index(drop=True)
    )
    grouped["peak_sec"] = grouped["onset_sec"] + 0.5 * window_sec

    if len(grouped) <= 1 or merge_window_sec <= 0:
        return grouped[["onset_sec", "peak_sec", "confidence_score", "n_channels"]].reset_index(drop=True)

    peaks = grouped["peak_sec"].to_numpy(dtype=np.float64)
    scores = grouped["confidence_score"].to_numpy(dtype=np.float64)
    keep: list[int] = [0]
    for i in range(1, len(grouped)):
        if peaks[i] - peaks[keep[-1]] < merge_window_sec:
            if scores[i] > scores[keep[-1]]:
                keep[-1] = i
        else:
            keep.append(i)
    return grouped.iloc[keep][["onset_sec", "peak_sec", "confidence_score", "n_channels"]].reset_index(drop=True)
