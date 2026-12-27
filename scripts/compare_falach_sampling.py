"""Compare Falach et al. (2024) exact 1:1 pipeline vs. unbalanced-trained LightGBM.

Models compared (all using the exact 14 Falach features & default LGBMClassifier):
  1. Falach Exact (GitHub seed=42):
       Verbatim final_pipeline.ipynb logic — imblearn.RandomUnderSampler(random_state=42)
       on the 402 IED-bearing channels, default LGBMClassifier().
  2. Falach 1:1 (5-seed mean):
       Same 1:1 RandomUnderSampler on IED-bearing channels averaged over 5 seeds
       (42, 101, 202, 303, 404).
  3. Unbalanced (IED channels):
       Trained on ALL epochs of the 402 IED-bearing channels (~1.29% positive, no undersampling).
  4. Unbalanced (All 827 monopolar ch):
       Trained on ALL epochs of all 827 monopolar channels (~0.62% positive, no undersampling).

Evaluation regimes:
  - 5-Fold Stratified CV:
      (a) Verbatim GitHub Cell 6+10 check (global 1:1 before 5-fold split)
      (b) Unified leak-free 5-fold split of all 598,188 BIDS epochs, scoring every model on:
          * 1:1 balanced test (IED channels)
          * Full unbalanced test — IED-bearing channels (1.29% pos)
          * Full unbalanced test — All 827 monopolar channels (0.62% pos)
  - 25-Fold Leave-One-Subject-Out (LOSO):
      (a) Verbatim GitHub Cell 6+12 check (global 1:1 before LOSO)
      (b) Unified leak-free 25-fold LOSO, scoring every model on:
          * Strict per-subject 1:1 balanced test (IED channels)
          * Full continuous BIDS — IED-bearing channels (286,736 epochs, 1.29% pos)
          * Full continuous BIDS — All 827 monopolar channels (598,188 epochs, 0.62% pos)
          * Continuous event-level matching (+/-0.25 s) against all 853 expert IEDs
  - 5-Minute Rambam Patient 3 Firing-Rate Estimation:
      First 300 s (86 monopolar channels, 4096 -> 1000 Hz, 0.1-499 Hz bandpass, 50 Hz notch),
      comparing flagged channel-epochs/min and multi-channel events/min for all 4 models
      trained on all 25 BIDS subjects.

Run with:
    .venv/Scripts/python.exe scripts/compare_falach_sampling.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_detector_bids import match_events  # noqa: E402

from ied_detector.data_loader import discover_recordings, load_recording  # noqa: E402
from ied_detector.displayer import BidsEventsDisplayer  # noqa: E402
from ied_detector.falach_lgbm import (  # noqa: E402
    FALACH_FEATURES,
    FalachConfig,
    _condition_signal_1khz,
    aggregate_subject_epochs_to_events,
    extract_channel_epochs_features,
    load_bids_channel_onsets,
)
from ied_detector.signal_utils import is_bipolar_name  # noqa: E402

BIDS_ROOT = Path("data/public_bids/ieeg_ieds_bids")
RAMBAM_PATH = Path("data/rambam/Patient3_ieeg_20260716_025051.parquet")
CACHE_DIR = Path(".cache")
BIDS_EPOCH_CACHE = CACHE_DIR / "falach_bids_all_monopolar.parquet"
RAMBAM_5MIN_CACHE = CACHE_DIR / "falach_rambam_p3_5min.parquet"
RESULTS_JSON = CACHE_DIR / "falach_sampling_comparison.json"

SEEDS = (42, 101, 202, 303, 404)
FEAT_COLS = list(FALACH_FEATURES)
RAMBAM_DURATION_SEC = 300.0  # 5 minutes


def make_lgbm(n_jobs: int = 4) -> lgb.LGBMClassifier:
    """Default LGBMClassifier matching final_pipeline.ipynb (silencing stdout only)."""
    return lgb.LGBMClassifier(n_jobs=n_jobs, verbosity=-1)


def make_lgbm_unbalanced_stable(n_jobs: int = 4) -> lgb.LGBMClassifier:
    """Imbalance-stable LightGBM (prevents tiny-Hessian leaf logit explosion at 0.6% prevalence)."""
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
        random_state=42,
        n_jobs=n_jobs,
        verbosity=-1,
    )


def reorder_ied_like_github(ied_df: pd.DataFrame) -> pd.DataFrame:
    """Order rows of IED-bearing channels identically to final_pipeline.ipynb Cell 4."""
    order_keys: list[tuple[str, str, int]] = []
    for subj_num in range(1, 26):
        sid = f"sub-{subj_num:02d}"
        chans = list(load_bids_channel_onsets(BIDS_ROOT, sid).keys())
        for rank, ch in enumerate(chans):
            order_keys.append((sid, ch, rank))
    order_df = pd.DataFrame(order_keys, columns=["subject_id", "chan_name", "_ch_rank"])
    merged = ied_df.merge(order_df, on=["subject_id", "chan_name"], how="inner")
    merged = merged.sort_values(["subject_id", "_ch_rank", "epoch_id"], kind="mergesort")
    return merged.drop(columns=["_ch_rank"]).reset_index(drop=True)


def rus_indices(y: np.ndarray, seed: int) -> np.ndarray:
    """Exact imblearn RandomUnderSampler indices."""
    rus = RandomUnderSampler(random_state=seed)
    idx = np.arange(len(y)).reshape(-1, 1)
    idx_res, _ = rus.fit_resample(idx, y)
    return idx_res.ravel()


def binary_metrics_at_thr(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict[str, float]:
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc_prob": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc_prob": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "roc_auc_hard": float(roc_auc_score(y_true, y_pred)) if has_both else float("nan"),
        "pr_auc_hard": float(average_precision_score(y_true, y_pred)) if has_both else float("nan"),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def best_f1_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Find the operating threshold maximizing F1 on (y_true, y_prob)."""
    prec, rec, thrs = precision_recall_curve(y_true, y_prob)
    if len(thrs) == 0:
        return binary_metrics_at_thr(y_true, y_prob, 0.5)
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_i = int(np.argmax(f1s))
    return binary_metrics_at_thr(y_true, y_prob, float(thrs[best_i]))


def summarize_prob_eval(y_true: np.ndarray, y_prob: np.ndarray, dur_min: float | None = None) -> dict:
    """Evaluate a probability vector at thr=0.50, thr=0.80, and optimal F1 threshold."""
    m50 = binary_metrics_at_thr(y_true, y_prob, 0.50)
    m80 = binary_metrics_at_thr(y_true, y_prob, 0.80)
    mopt = best_f1_metrics(y_true, y_prob)
    if dur_min is not None and dur_min > 0:
        for m in (m50, m80, mopt):
            m["fp_per_min"] = float(m["FP"] / dur_min)
    return {
        "roc_auc_prob": m50["roc_auc_prob"],
        "pr_auc_prob": m50["pr_auc_prob"],
        "thr_0.50": m50,
        "thr_0.80": m80,
        "thr_opt_f1": mopt,
    }


def avg_summary_dicts(items: list[dict]) -> dict:
    """Average summarize_prob_eval outputs across seeds."""
    out: dict = {
        "roc_auc_prob": float(np.mean([x["roc_auc_prob"] for x in items])),
        "pr_auc_prob": float(np.mean([x["pr_auc_prob"] for x in items])),
    }
    for subk in ("thr_0.50", "thr_0.80", "thr_opt_f1"):
        keys = items[0][subk].keys()
        out[subk] = {k: float(np.mean([x[subk][k] for x in items])) for k in keys}
    return out


def avg_metric_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    keys = [k for k in items[0].keys()]
    return {k: float(np.nanmean([x[k] for x in items])) for k in keys}


def run_github_verbatim_checks(ied_gh: pd.DataFrame) -> dict:
    """Verbatim reproduction of final_pipeline.ipynb Cells 6, 10, 12 (seed=42 and 5-seed mean)."""
    X_all = ied_gh[FEAT_COLS]
    y_all = ied_gh["label"].to_numpy(dtype=int)
    subjs_all = ied_gh["subject_id"].to_numpy()

    def _run_seed(seed: int) -> tuple[dict[str, float], dict[str, float]]:
        sel = rus_indices(y_all, seed)
        X = X_all.iloc[sel].reset_index(drop=True)
        y = y_all[sel]
        subjs = subjs_all[sel]

        # Cell 10: 5-fold StratifiedKFold(n_splits=5, shuffle=True, random_state=15)
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=15)
        cv_folds = []
        for tr, te in kf.split(X, y):
            model = make_lgbm()
            model.fit(X.iloc[tr], y[tr])
            probs = model.predict_proba(X.iloc[te])[:, 1]
            cv_folds.append(binary_metrics_at_thr(y[te], probs, 0.50))

        # Cell 12: 25-fold LOSO on globally undersampled x, y
        loso_folds = []
        for subj_num in range(1, 26):
            sid = f"sub-{subj_num:02d}"
            te_m = subjs == sid
            tr_m = ~te_m
            if te_m.sum() == 0 or len(np.unique(y[te_m])) < 2:
                continue
            model = make_lgbm()
            model.fit(X.loc[tr_m], y[tr_m])
            probs = model.predict_proba(X.loc[te_m])[:, 1]
            loso_folds.append(binary_metrics_at_thr(y[te_m], probs, 0.50))

        return avg_metric_dicts(cv_folds), avg_metric_dicts(loso_folds)

    cv_seeds, loso_seeds = [], []
    for seed in SEEDS:
        t_s = time.perf_counter()
        cv_m, loso_m = _run_seed(seed)
        cv_seeds.append(cv_m)
        loso_seeds.append(loso_m)
        print(f"  [GitHub verbatim] seed={seed} done ({time.perf_counter()-t_s:.1f}s)", flush=True)

    return {
        "cv5_github_seed42": cv_seeds[0],
        "cv5_github_5seed_mean": avg_metric_dicts(cv_seeds),
        "loso_github_seed42": loso_seeds[0],
        "loso_github_5seed_mean": avg_metric_dicts(loso_seeds),
    }


def run_unified_5fold_cv(all_df: pd.DataFrame, total_dur_min: float) -> dict:
    """Leak-free 5-fold CV comparing all 4 training strategies on identical held-out folds.

    Every model is evaluated on:
      - 1:1 balanced test (IED-bearing channels inside held-out fold)
      - Full unbalanced test — IED-bearing channels (1.29% pos)
      - Full unbalanced test — All 827 monopolar channels (0.62% pos)
    """
    X_all = all_df[FEAT_COLS]
    y_all = all_df["label"].to_numpy(dtype=int)
    ied_mask = all_df["is_ied_channel"].to_numpy(dtype=bool)
    n = len(all_df)

    # Stratify jointly on (is_ied_channel, label) so every fold has exact proportions
    strat_key = ied_mask.astype(int) * 2 + y_all
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=15)

    # Out-of-fold probability arrays
    oof_1to1_seeds = np.zeros((len(SEEDS), n), dtype=np.float32)
    oof_unbal_ied = np.zeros(n, dtype=np.float32)
    oof_unbal_all = np.zeros(n, dtype=np.float32)
    oof_unbal_all_reg = np.zeros(n, dtype=np.float32)

    t0 = time.perf_counter()
    for fold_idx, (tr_idx, te_idx) in enumerate(kf.split(X_all, strat_key), 1):
        tr_ied_idx = tr_idx[ied_mask[tr_idx]]
        y_tr_ied = y_all[tr_ied_idx]
        X_te = X_all.iloc[te_idx]

        # Models 1 & 2: 1:1 RandomUnderSampler on training IED channels (5 seeds; seed 42 is Model 1)
        for s_idx, seed in enumerate(SEEDS):
            sub = rus_indices(y_tr_ied, seed)
            sel_idx = tr_ied_idx[sub]
            model = make_lgbm()
            model.fit(X_all.iloc[sel_idx], y_all[sel_idx])
            oof_1to1_seeds[s_idx, te_idx] = model.predict_proba(X_te)[:, 1].astype(np.float32)

        # Model 3: Unbalanced (default LGBM) on training IED channels
        m_ied = make_lgbm()
        m_ied.fit(X_all.iloc[tr_ied_idx], y_tr_ied)
        oof_unbal_ied[te_idx] = m_ied.predict_proba(X_te)[:, 1].astype(np.float32)

        # Model 4: Unbalanced (default LGBM) on ALL training monopolar channels
        m_all = make_lgbm()
        m_all.fit(X_all.iloc[tr_idx], y_all[tr_idx])
        oof_unbal_all[te_idx] = m_all.predict_proba(X_te)[:, 1].astype(np.float32)

        # Model 5: Unbalanced (imbalance-stable regularized LGBM) on ALL training monopolar channels
        m_all_reg = make_lgbm_unbalanced_stable()
        m_all_reg.fit(X_all.iloc[tr_idx], y_all[tr_idx])
        oof_unbal_all_reg[te_idx] = m_all_reg.predict_proba(X_te)[:, 1].astype(np.float32)

        print(f"  [5-fold CV] fold {fold_idx}/5 done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Build 5 balanced 1:1 test index draws on IED-bearing channels for clean 1:1 evaluation
    ied_indices = np.flatnonzero(ied_mask)
    y_ied = y_all[ied_indices]
    bal_test_draws = [ied_indices[rus_indices(y_ied, s)] for s in SEEDS]

    def _eval_model(probs_list: list[np.ndarray]) -> dict:
        # 1:1 balanced test (averaged across 5 test draws for deterministic models, or paired seed for 1:1)
        bal_items = []
        for s_idx, p in enumerate(probs_list):
            if len(probs_list) == len(bal_test_draws):
                idx = bal_test_draws[s_idx]
                bal_items.append(summarize_prob_eval(y_all[idx], p[idx]))
            else:
                for idx in bal_test_draws:
                    bal_items.append(summarize_prob_eval(y_all[idx], p[idx]))

        ied_items = [summarize_prob_eval(y_ied, p[ied_mask], dur_min=total_dur_min) for p in probs_list]
        all_items = [summarize_prob_eval(y_all, p, dur_min=total_dur_min) for p in probs_list]
        return {
            "test_1to1_balanced": avg_summary_dicts(bal_items),
            "test_full_ied_channels": avg_summary_dicts(ied_items),
            "test_full_all_monopolar": avg_summary_dicts(all_items),
        }

    return {
        "falach_1to1_seed42": _eval_model([oof_1to1_seeds[0]]),
        "falach_1to1_5seed_mean": _eval_model([oof_1to1_seeds[i] for i in range(len(SEEDS))]),
        "unbalanced_ied_channels": _eval_model([oof_unbal_ied]),
        "unbalanced_all_monopolar": _eval_model([oof_unbal_all]),
        "unbalanced_all_monopolar_reg": _eval_model([oof_unbal_all_reg]),
    }


def eval_event_level(
    all_df: pd.DataFrame,
    probs_vec: np.ndarray,
    gt_map: dict[str, np.ndarray],
    dur_map: dict[str, float],
    tol_sec: float = 0.25,
    merge_window_sec: float = 0.20,
) -> dict:
    """Continuous event-level matching across all 827 monopolar channels against 853 expert IEDs."""
    total_dur_min = sum(dur_map.values()) / 60.0
    work = all_df[["subject_id", "epoch_id", "onset_sec"]].copy()
    work["prob"] = probs_vec
    ep_max = (
        work.groupby(["subject_id", "epoch_id"], sort=True)
        .agg(onset_sec=("onset_sec", "first"), prob=("prob", "max"))
        .reset_index()
    )
    by_subj = {
        s: (g["onset_sec"].to_numpy(dtype=np.float64) + 0.125, g["prob"].to_numpy(dtype=np.float64))
        for s, g in ep_max.groupby("subject_id")
    }

    # Dense threshold grid covering both calibrated unbalanced models (0.002..0.99) and 1:1 models (0.10..0.995)
    thresholds = sorted(
        set(
            [0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
            + [round(x, 2) for x in np.linspace(0.50, 0.96, 24)]
            + [0.97, 0.975, 0.98, 0.985, 0.99, 0.993, 0.995]
        )
    )

    sweep = []
    for thr in thresholds:
        tot_tp = tot_fn = tot_fp = 0
        s_recs = []
        for sid, gt_times in sorted(gt_map.items()):
            pair = by_subj.get(sid)
            if pair is None:
                pks = np.array([], dtype=np.float64)
            else:
                peaks_all, probs_all = pair
                mask = probs_all >= thr
                p_sel = peaks_all[mask]
                s_sel = probs_all[mask]
                if len(p_sel) <= 1 or merge_window_sec <= 0:
                    pks = p_sel
                else:
                    keep = [0]
                    for i in range(1, len(p_sel)):
                        if p_sel[i] - p_sel[keep[-1]] < merge_window_sec:
                            if s_sel[i] > s_sel[keep[-1]]:
                                keep[-1] = i
                        else:
                            keep.append(i)
                    pks = p_sel[keep]
            tp, fn, fp = match_events(pks, gt_times, tol_sec)
            tot_tp += tp
            tot_fn += fn
            tot_fp += fp
            if len(gt_times) > 0:
                s_recs.append(tp / len(gt_times))
        rec = tot_tp / max(tot_tp + tot_fn, 1)
        prec = tot_tp / max(tot_tp + tot_fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        sweep.append(
            {
                "threshold": float(thr),
                "recall": float(rec),
                "mean_subj_recall": float(np.mean(s_recs)) if s_recs else 0.0,
                "precision": float(prec),
                "f1": float(f1),
                "TP": int(tot_tp),
                "FP": int(tot_fp),
                "FN": int(tot_fn),
                "tp_per_min": float(tot_tp / total_dur_min),
                "fp_per_min": float(tot_fp / total_dur_min),
            }
        )

    def _at_exact_thr(target_thr: float) -> dict:
        return min(sweep, key=lambda r: abs(r["threshold"] - target_thr))

    best_f1_row = max(sweep, key=lambda r: r["f1"])
    matched = {}
    for target in (0.90, 0.85, 0.80, 0.75):
        elig = [r for r in sweep if r["recall"] >= target]
        if elig:
            # Among thresholds achieving >= target recall, pick lowest FP/min
            matched[f"R{int(target*100)}"] = min(elig, key=lambda r: r["fp_per_min"])
        else:
            matched[f"R{int(target*100)}"] = max(sweep, key=lambda r: r["recall"])

    return {
        "thr_0.50": _at_exact_thr(0.50),
        "thr_0.80": _at_exact_thr(0.80),
        "max_f1": best_f1_row,
        "matched_recall": matched,
    }


def avg_event_evals(evals: list[dict]) -> dict:
    def _avg_row(rows: list[dict]) -> dict:
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    out = {
        "thr_0.50": _avg_row([e["thr_0.50"] for e in evals]),
        "thr_0.80": _avg_row([e["thr_0.80"] for e in evals]),
        "max_f1": _avg_row([e["max_f1"] for e in evals]),
        "matched_recall": {},
    }
    for k in evals[0]["matched_recall"]:
        out["matched_recall"][k] = _avg_row([e["matched_recall"][k] for e in evals])
    return out


def run_unified_loso(
    all_df: pd.DataFrame,
    gt_map: dict[str, np.ndarray],
    dur_map: dict[str, float],
) -> dict:
    """Leak-free 25-fold LOSO comparing all 4 training strategies on every BIDS test regime."""
    X_all = all_df[FEAT_COLS]
    y_all = all_df["label"].to_numpy(dtype=int)
    ied_mask = all_df["is_ied_channel"].to_numpy(dtype=bool)
    subj_arr = all_df["subject_id"].to_numpy()
    all_subjs = sorted(all_df["subject_id"].unique())
    n = len(all_df)
    total_dur_min = sum(dur_map.values()) / 60.0

    probs_1to1_seeds = np.zeros((len(SEEDS), n), dtype=np.float32)
    probs_unbal_ied = np.zeros(n, dtype=np.float32)
    probs_unbal_all = np.zeros(n, dtype=np.float32)
    probs_unbal_all_reg = np.zeros(n, dtype=np.float32)

    t0 = time.perf_counter()
    for idx_s, sid in enumerate(all_subjs, 1):
        te_mask = subj_arr == sid
        tr_all_idx = np.flatnonzero(~te_mask)
        tr_ied_idx = np.flatnonzero(ied_mask & (~te_mask))
        y_tr_ied = y_all[tr_ied_idx]
        X_te = X_all.loc[te_mask]

        for s_idx, seed in enumerate(SEEDS):
            sub = rus_indices(y_tr_ied, seed)
            sel = tr_ied_idx[sub]
            model = make_lgbm()
            model.fit(X_all.iloc[sel], y_all[sel])
            probs_1to1_seeds[s_idx, te_mask] = model.predict_proba(X_te)[:, 1].astype(np.float32)

        m_ied = make_lgbm()
        m_ied.fit(X_all.iloc[tr_ied_idx], y_tr_ied)
        probs_unbal_ied[te_mask] = m_ied.predict_proba(X_te)[:, 1].astype(np.float32)

        m_all = make_lgbm()
        m_all.fit(X_all.iloc[tr_all_idx], y_all[tr_all_idx])
        probs_unbal_all[te_mask] = m_all.predict_proba(X_te)[:, 1].astype(np.float32)

        m_all_reg = make_lgbm_unbalanced_stable()
        m_all_reg.fit(X_all.iloc[tr_all_idx], y_all[tr_all_idx])
        probs_unbal_all_reg[te_mask] = m_all_reg.predict_proba(X_te)[:, 1].astype(np.float32)

        if idx_s % 5 == 0 or idx_s == len(all_subjs):
            print(f"  [25-fold LOSO] {idx_s:2d}/{len(all_subjs)} subjects done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Precompute strict per-subject 1:1 test sets (averaged over 5 seeds)
    persubj_draws: list[list[np.ndarray]] = []
    for seed in SEEDS:
        subj_idx_list = []
        for sid in all_subjs:
            s_ied_idx = np.flatnonzero(ied_mask & (subj_arr == sid))
            y_s = y_all[s_ied_idx]
            if len(np.unique(y_s)) < 2:
                continue
            subj_idx_list.append(s_ied_idx[rus_indices(y_s, seed)])
        persubj_draws.append(subj_idx_list)

    # Also pooled 1:1 balanced test draws (all IED epochs undersampled globally 1:1)
    ied_indices = np.flatnonzero(ied_mask)
    y_ied = y_all[ied_indices]
    pooled_bal_draws = [ied_indices[rus_indices(y_ied, s)] for s in SEEDS]

    def _eval_loso_model(probs_list: list[np.ndarray]) -> dict:
        # 1. Per-subject strict 1:1 LOSO mean (matching paper's per-subject macro average)
        ps_50, ps_opt = [], []
        for s_idx, p in enumerate(probs_list):
            draws_to_use = [persubj_draws[s_idx]] if len(probs_list) == len(persubj_draws) else persubj_draws
            for subj_list in draws_to_use:
                m50_subjs = [binary_metrics_at_thr(y_all[idx], p[idx], 0.50) for idx in subj_list]
                ps_50.append(avg_metric_dicts(m50_subjs))
                # For opt F1 on per-subject 1:1, compute optimal threshold on pooled 1:1 then apply per subject
                all_idx = np.concatenate(subj_list)
                opt_thr = best_f1_metrics(y_all[all_idx], p[all_idx])["threshold"]
                mopt_subjs = [binary_metrics_at_thr(y_all[idx], p[idx], opt_thr) for idx in subj_list]
                ps_opt.append(avg_metric_dicts(mopt_subjs))

        # 2. Pooled 1:1 balanced test
        pooled_bal_items = []
        for s_idx, p in enumerate(probs_list):
            if len(probs_list) == len(pooled_bal_draws):
                idx = pooled_bal_draws[s_idx]
                pooled_bal_items.append(summarize_prob_eval(y_all[idx], p[idx]))
            else:
                for idx in pooled_bal_draws:
                    pooled_bal_items.append(summarize_prob_eval(y_all[idx], p[idx]))

        # 3. Full continuous IED-bearing channels & All 827 monopolar channels
        ied_items = [summarize_prob_eval(y_ied, p[ied_mask], dur_min=total_dur_min) for p in probs_list]
        all_items = [summarize_prob_eval(y_all, p, dur_min=total_dur_min) for p in probs_list]

        # 4. Event-level continuous matching (+/-0.25 s, all 827 channels, 853 expert IEDs)
        ev_items = [eval_event_level(all_df, p, gt_map, dur_map, tol_sec=0.25) for p in probs_list]

        return {
            "test_1to1_persubj_thr050": avg_metric_dicts(ps_50),
            "test_1to1_persubj_opt_f1": avg_metric_dicts(ps_opt),
            "test_1to1_pooled": avg_summary_dicts(pooled_bal_items),
            "test_full_ied_channels": avg_summary_dicts(ied_items),
            "test_full_all_monopolar": avg_summary_dicts(all_items),
            "test_event_level_all_monopolar": avg_event_evals(ev_items),
        }

    return {
        "falach_1to1_seed42": _eval_loso_model([probs_1to1_seeds[0]]),
        "falach_1to1_5seed_mean": _eval_loso_model([probs_1to1_seeds[i] for i in range(len(SEEDS))]),
        "unbalanced_ied_channels": _eval_loso_model([probs_unbal_ied]),
        "unbalanced_all_monopolar": _eval_loso_model([probs_unbal_all]),
        "unbalanced_all_monopolar_reg": _eval_loso_model([probs_unbal_all_reg]),
    }


def load_or_extract_rambam_5min() -> pd.DataFrame:
    """Extract exact 14 Falach features on the first 5 minutes of Rambam Patient 3 (86 mono ch)."""
    if RAMBAM_5MIN_CACHE.exists():
        df = pd.read_parquet(RAMBAM_5MIN_CACHE)
        print(f"Loaded cached 5-min Rambam features: {len(df):,} channel-epochs ({df['chan_name'].nunique()} ch)", flush=True)
        return df

    t0 = time.perf_counter()
    from ied_detector.data_loader import RecordingInfo

    info = RecordingInfo(subject_id="rambam", recording_id=RAMBAM_PATH.stem, path=RAMBAM_PATH)
    rec = load_recording(info)
    mono_chs = [c for c in rec.ch_names if not is_bipolar_name(c)]
    cfg = FalachConfig(apply_filters=True, line_freq=50.0)

    print(
        f"Extracting 14 Falach features on first {RAMBAM_DURATION_SEC:.0f}s of Rambam Patient 3 "
        f"({len(mono_chs)} mono ch, {rec.sfreq:.0f} Hz -> 1000 Hz)...",
        flush=True,
    )
    parts: list[pd.DataFrame] = []
    chunk_size = 16
    for start_i in range(0, len(mono_chs), chunk_size):
        batch_chs = mono_chs[start_i : start_i + chunk_size]
        _, raw_data, loaded_names = rec.get_window(0.0, RAMBAM_DURATION_SEC, channels=batch_chs)
        x_cond, fs = _condition_signal_1khz(raw_data, rec.sfreq, cfg, recording_line_freq=50.0)
        for ch_i, ch in enumerate(loaded_names):
            part = extract_channel_epochs_features(
                x_cond[ch_i], fs, "rambam_p3", ch, cfg=cfg, onsets_sec=None, is_ied_channel=False
            )
            if not part.empty:
                parts.append(part)
        print(
            f"  [Rambam 5m] {min(start_i + chunk_size, len(mono_chs)):2d}/{len(mono_chs)} channels "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    df = pd.concat(parts, ignore_index=True)
    for col in FEAT_COLS:
        df[col] = df[col].astype(np.float32)
    df.to_parquet(RAMBAM_5MIN_CACHE, index=False)
    print(f"Cached {len(df):,} Rambam 5-min channel-epochs -> {RAMBAM_5MIN_CACHE}", flush=True)
    return df


def run_rambam_5min_firing_rates(all_df: pd.DataFrame, loso_res: dict) -> dict:
    """Train all 4 models on all 25 BIDS subjects and estimate firing rates on 5 min of Rambam P3."""
    ram_df = load_or_extract_rambam_5min()
    X_ram = ram_df[FEAT_COLS]
    dur_min = RAMBAM_DURATION_SEC / 60.0

    X_all = all_df[FEAT_COLS]
    y_all = all_df["label"].to_numpy(dtype=int)
    ied_idx = np.flatnonzero(all_df["is_ied_channel"].to_numpy(dtype=bool))
    y_ied = y_all[ied_idx]

    # Train models on full 25-subject BIDS
    ram_probs_1to1 = []
    for seed in SEEDS:
        sel = ied_idx[rus_indices(y_ied, seed)]
        m = make_lgbm()
        m.fit(X_all.iloc[sel], y_all[sel])
        ram_probs_1to1.append(m.predict_proba(X_ram)[:, 1].astype(np.float32))

    m_unbal_ied = make_lgbm()
    m_unbal_ied.fit(X_all.iloc[ied_idx], y_ied)
    ram_prob_unbal_ied = m_unbal_ied.predict_proba(X_ram)[:, 1].astype(np.float32)

    m_unbal_all = make_lgbm()
    m_unbal_all.fit(X_all, y_all)
    ram_prob_unbal_all = m_unbal_all.predict_proba(X_ram)[:, 1].astype(np.float32)

    m_unbal_all_reg = make_lgbm_unbalanced_stable()
    m_unbal_all_reg.fit(X_all, y_all)
    ram_prob_unbal_all_reg = m_unbal_all_reg.predict_proba(X_ram)[:, 1].astype(np.float32)

    def _firing_stats(probs_list: list[np.ndarray], model_key: str) -> dict:
        ev_loso = loso_res[model_key]["test_event_level_all_monopolar"]
        thr_r80 = float(ev_loso["matched_recall"]["R80"]["threshold"])
        thr_maxf1 = float(ev_loso["max_f1"]["threshold"])
        specs = [
            ("thr_0.50", 0.50),
            ("thr_0.80", 0.80),
            ("bids_R80_thr", thr_r80),
            ("bids_maxF1_thr", thr_maxf1),
        ]
        out: dict = {
            "n_channels": int(ram_df["chan_name"].nunique()),
            "n_channel_epochs": int(len(ram_df)),
            "duration_min": dur_min,
            "bids_R80_threshold": thr_r80,
            "bids_maxF1_threshold": thr_maxf1,
        }
        for name, thr in specs:
            ch_ep_rates, ch_ep_pcts, ev_rates = [], [], []
            for p in probs_list:
                n_pos_ep = int((p >= thr).sum())
                ch_ep_rates.append(n_pos_ep / dur_min)
                ch_ep_pcts.append(100.0 * n_pos_ep / len(ram_df))
                work = ram_df[["epoch_id", "onset_sec"]].copy()
                work["prob"] = p
                ep_max = work.groupby("epoch_id", sort=True).agg(onset_sec=("onset_sec", "first"), prob=("prob", "max")).reset_index()
                evs = aggregate_subject_epochs_to_events(ep_max, prob_col="prob", threshold=thr, merge_window_sec=0.20, window_sec=0.25)
                ev_rates.append(len(evs) / dur_min)
            out[name] = {
                "threshold": thr,
                "flagged_ch_epochs_per_min": float(np.mean(ch_ep_rates)),
                "flagged_ch_epochs_pct": float(np.mean(ch_ep_pcts)),
                "events_per_min": float(np.mean(ev_rates)),
            }
        return out

    return {
        "falach_1to1_seed42": _firing_stats([ram_probs_1to1[0]], "falach_1to1_seed42"),
        "falach_1to1_5seed_mean": _firing_stats(ram_probs_1to1, "falach_1to1_5seed_mean"),
        "unbalanced_ied_channels": _firing_stats([ram_prob_unbal_ied], "unbalanced_ied_channels"),
        "unbalanced_all_monopolar": _firing_stats([ram_prob_unbal_all], "unbalanced_all_monopolar"),
        "unbalanced_all_monopolar_reg": _firing_stats([ram_prob_unbal_all_reg], "unbalanced_all_monopolar_reg"),
    }


def main() -> None:
    t_start = time.perf_counter()
    assert BIDS_EPOCH_CACHE.exists(), f"Missing cache {BIDS_EPOCH_CACHE}"
    all_df = pd.read_parquet(BIDS_EPOCH_CACHE)
    print(f"Loaded BIDS cache: {len(all_df):,} rows ({all_df['label'].sum():,} positive)", flush=True)

    # Load ground-truth expert IED timestamps and durations for event-level LOSO
    recs = discover_recordings(BIDS_ROOT)
    bids_disp = BidsEventsDisplayer(window_sec=0.3)
    gt_map: dict[str, np.ndarray] = {}
    dur_map: dict[str, float] = {}
    for info in recs:
        rec = load_recording(info)
        dur_map[info.subject_id] = float(rec.duration_sec)
        gt = bids_disp.get_candidates(rec)
        gt_map[info.subject_id] = (gt["onset_sec"] + gt["duration_sec"] / 2.0).to_numpy(float) if not gt.empty else np.array([])
    total_dur_min = sum(dur_map.values()) / 60.0
    print(f"BIDS ground truth: {sum(len(v) for v in gt_map.values())} expert IEDs over {total_dur_min:.2f} min", flush=True)

    print("\n=== 1. Verbatim GitHub final_pipeline.ipynb checks (Cells 6, 10, 12) ===", flush=True)
    ied_gh = reorder_ied_like_github(all_df.loc[all_df["is_ied_channel"]].copy())
    gh_res = run_github_verbatim_checks(ied_gh)
    for k, m in gh_res.items():
        print(
            f"  {k:26s}: acc={m['accuracy']*100:5.2f}% prec={m['precision']*100:5.2f}% "
            f"rec={m['recall']*100:5.2f}% spec={m['specificity']*100:5.2f}% f1={m['f1']*100:5.2f}% "
            f"roc_hard={m['roc_auc_hard']*100:5.2f}% roc_prob={m['roc_auc_prob']*100:5.2f}% "
            f"pr_hard={m['pr_auc_hard']*100:5.2f}% pr_prob={m['pr_auc_prob']*100:5.2f}%",
            flush=True,
        )

    print("\n=== 2. Unified leak-free 5-Fold Stratified CV (all 4 models x 3 test regimes) ===", flush=True)
    cv5_res = run_unified_5fold_cv(all_df, total_dur_min)

    print("\n=== 3. Unified leak-free 25-Fold LOSO (all 4 models x epoch + event regimes) ===", flush=True)
    loso_res = run_unified_loso(all_df, gt_map, dur_map)

    print("\n=== 4. 5-Minute Rambam Patient 3 Firing-Rate Estimation ===", flush=True)
    ram_res = run_rambam_5min_firing_rates(all_df, loso_res)

    results = {
        "meta": {
            "n_bids_subjects": len(recs),
            "total_bids_duration_min": total_dur_min,
            "n_bids_expert_ieds": int(sum(len(v) for v in gt_map.values())),
            "n_all_epochs": int(len(all_df)),
            "n_ied_epochs": int(all_df["is_ied_channel"].sum()),
            "n_pos_epochs": int(all_df["label"].sum()),
            "seeds": list(SEEDS),
            "rambam_duration_sec": RAMBAM_DURATION_SEC,
        },
        "github_verbatim": gh_res,
        "cv5_unified": cv5_res,
        "loso_unified": loso_res,
        "rambam_5min": ram_res,
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full comparison results -> {RESULTS_JSON} (total {time.perf_counter()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
