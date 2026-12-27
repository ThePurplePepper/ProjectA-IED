"""Full reproduction and evaluation of Falach et al. (2024) on the 25-subject BIDS dataset.

Evaluates three regimes using the exact 14-feature LightGBM pipeline in ``falach_lgbm.py``:
  - Regime A: Paper-faithful 1:1 balanced evaluation (5-fold CV, 25-fold LOSO, cross-hospital /
              cross-annotator generalization, and exact TreeSHAP / gain feature importances).
  - Regime B: Full unbalanced 250 ms epoch evaluation (no test under-sampling) on both
              (B1) IED-bearing channels only and (B2) all 827 monopolar channels.
  - Regime C: Continuous event-level comparison (greedy 1-to-1 matching at +/-0.25s and +/-0.50s)
              of Falach 1:1 LightGBM (LOSO) against our unsupervised v4 detector.

Run with:
    .venv/Scripts/python.exe scripts/eval_falach_bids.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_detector_bids import match_events  # noqa: E402

from ied_detector.data_loader import discover_recordings, load_recording  # noqa: E402
from ied_detector.detector import DetectorConfig, rescore_candidates, scan_range  # noqa: E402
from ied_detector.displayer import BidsEventsDisplayer  # noqa: E402
from ied_detector.falach_lgbm import (  # noqa: E402
    FALACH_DISPLAY_NAMES,
    FALACH_FEATURES,
    FalachConfig,
    aggregate_subject_epochs_to_events,
    compute_treeshap_importance,
    extract_subject_features,
    make_falach_lgbm,
    random_undersample_1to1,
)

BIDS_ROOT = Path("data/public_bids/ieeg_ieds_bids")
CACHE_DIR = Path(".cache")
EPOCH_CACHE = CACHE_DIR / "falach_bids_all_monopolar.parquet"
V4_CACHE = CACHE_DIR / "falach_cmp_v4_raw.parquet"
RESULTS_JSON = CACHE_DIR / "falach_eval_results.json"

SEEDS = (42, 101, 202, 303, 404)
THRESHOLDS_PROB = (0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98)
MATCH_RECALL_TARGETS = (0.95, 0.92, 0.90, 0.85, 0.80, 0.75, 0.68)


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.50) -> dict[str, float]:
    """Compute full classification metrics, reporting both probability-based and paper-exact hard AUC."""
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / max(tn + fp, 1))
    has_both = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": spec,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc_prob": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc_prob": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        # Paper-exact metrics from final_pipeline.ipynb (passed hard y_pred instead of y_prob)
        "roc_auc_hard": float(roc_auc_score(y_true, y_pred)) if has_both else float("nan"),
        "pr_auc_hard": float(average_precision_score(y_true, y_pred)) if has_both else float("nan"),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def _agg_seed_dicts(dicts: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = [k for k in dicts[0] if k not in ("TP", "FP", "FN", "TN")]
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([d[k] for d in dicts], dtype=float)
        out[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals))}
    return out


def load_or_extract_epochs(recs, cfg: FalachConfig) -> pd.DataFrame:
    if EPOCH_CACHE.exists():
        df = pd.read_parquet(EPOCH_CACHE)
        print(f"Loaded cached Falach epoch features: {len(df):,} rows across {df['subject_id'].nunique()} subjects", flush=True)
        return df

    t0 = time.perf_counter()
    parts: list[pd.DataFrame] = []
    for idx, info in enumerate(recs, 1):
        ts = time.perf_counter()
        rec = load_recording(info)
        part = extract_subject_features(rec, BIDS_ROOT, cfg=cfg, all_monopolar=True)
        parts.append(part)
        n_pos = int(part["label"].sum())
        n_ied_ch = int(part.loc[part["is_ied_channel"], "chan_name"].nunique())
        n_all_ch = int(part["chan_name"].nunique())
        print(
            f"  [{idx:2d}/{len(recs)}] {info.subject_id}: {n_all_ch:2d} mono ch ({n_ied_ch:2d} IED ch), "
            f"{len(part):6,d} epochs, {n_pos:4d} pos ({time.perf_counter()-ts:.1f}s)",
            flush=True,
        )
    df = pd.concat(parts, ignore_index=True)
    # Downcast floats to float32 for compact cache while keeping precision
    for col in FALACH_FEATURES:
        df[col] = df[col].astype(np.float32)
    df.to_parquet(EPOCH_CACHE, index=False)
    print(f"Extracted and cached {len(df):,} channel-epochs in {time.perf_counter()-t0:.1f}s -> {EPOCH_CACHE}", flush=True)
    return df


def load_or_extract_v4(recs) -> pd.DataFrame:
    if V4_CACHE.exists():
        df = pd.read_parquet(V4_CACHE)
        print(f"Loaded cached v4 raw candidates: {len(df):,} peaks", flush=True)
        return df
    t0 = time.perf_counter()
    cfg_v4 = DetectorConfig(floor_score=0.20)
    parts = []
    for info in recs:
        rec = load_recording(info)
        raw = scan_range(rec, cfg=cfg_v4)
        # Drop nested object cols for clean parquet
        raw = raw.drop(columns=[c for c in ("channels", "channel_scores") if c in raw.columns])
        parts.append(raw)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(V4_CACHE, index=False)
    print(f"Extracted and cached {len(df):,} v4 peaks in {time.perf_counter()-t0:.1f}s -> {V4_CACHE}", flush=True)
    return df


def eval_regime_a(ied_df: pd.DataFrame, hospital_map: dict[str, str], annotator_map: dict[str, str]) -> dict:
    """Regime A: Paper-faithful 1:1 balanced 5-fold CV, 25-fold LOSO, cross-hospital/annotator, TreeSHAP."""
    feat_cols = list(FALACH_FEATURES)
    all_subjs = sorted(ied_df["subject_id"].unique())

    # A1: 5-fold Stratified CV (1:1 globally under-sampled, averaged over 5 seeds)
    cv_seed_means = []
    shap_accum = pd.Series(0.0, index=feat_cols)
    gain_accum = pd.Series(0.0, index=feat_cols)
    shap_count = 0

    for seed in SEEDS:
        bal = random_undersample_1to1(ied_df, random_state=seed)
        X = bal[feat_cols]
        y = bal["label"].to_numpy(dtype=int)
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=15)
        fold_m = []
        for tr, te in kf.split(X, y):
            model = make_falach_lgbm(random_state=seed)
            model.fit(X.iloc[tr], y[tr])
            probs = model.predict_proba(X.iloc[te])[:, 1]
            fold_m.append(_binary_metrics(y[te], probs, thr=0.50))
            if seed == SEEDS[0]:
                shap_accum += compute_treeshap_importance(model, X.iloc[te])
                gain_accum += pd.Series(model.booster_.feature_importance(importance_type="gain"), index=feat_cols)
                shap_count += 1
        cv_seed_means.append({k: float(np.mean([m[k] for m in fold_m])) for k in fold_m[0] if k not in ("TP", "FP", "FN", "TN")})

    a1_summary = _agg_seed_dicts(cv_seed_means)

    # A2: 25-fold LOSO (both paper-exact global 1:1 before LOSO, and strict per-subject 1:1)
    loo_global_seed_means = []
    loo_persubj_seed_means = []

    for seed in SEEDS:
        # (a) Paper-exact: global 1:1 undersample first, then split by subject (final_pipeline.ipynb Cell 6+12)
        bal = random_undersample_1to1(ied_df, random_state=seed)
        subj_m_glob = []
        for sid in all_subjs:
            te_mask = (bal["subject_id"] == sid).to_numpy()
            tr_mask = ~te_mask
            if te_mask.sum() == 0 or len(np.unique(bal.loc[te_mask, "label"])) < 2:
                continue
            model = make_falach_lgbm(random_state=seed)
            model.fit(bal.loc[tr_mask, feat_cols], bal.loc[tr_mask, "label"].to_numpy(int))
            probs = model.predict_proba(bal.loc[te_mask, feat_cols])[:, 1]
            subj_m_glob.append(_binary_metrics(bal.loc[te_mask, "label"].to_numpy(int), probs, thr=0.50))
        loo_global_seed_means.append(
            {k: float(np.mean([m[k] for m in subj_m_glob])) for k in subj_m_glob[0] if k not in ("TP", "FP", "FN", "TN")}
        )

        # (b) Strict per-subject 1:1: undersample train 1:1 and test subject strictly 1:1
        subj_m_ps = []
        for sid in all_subjs:
            tr_df = random_undersample_1to1(ied_df.loc[ied_df["subject_id"] != sid], random_state=seed)
            te_df = random_undersample_1to1(ied_df.loc[ied_df["subject_id"] == sid], random_state=seed)
            if te_df.empty or len(np.unique(te_df["label"])) < 2:
                continue
            model = make_falach_lgbm(random_state=seed)
            model.fit(tr_df[feat_cols], tr_df["label"].to_numpy(int))
            probs = model.predict_proba(te_df[feat_cols])[:, 1]
            subj_m_ps.append(_binary_metrics(te_df["label"].to_numpy(int), probs, thr=0.50))
        loo_persubj_seed_means.append(
            {k: float(np.mean([m[k] for m in subj_m_ps])) for k in subj_m_ps[0] if k not in ("TP", "FP", "FN", "TN")}
        )

    a2_global = _agg_seed_dicts(loo_global_seed_means)
    a2_persubj = _agg_seed_dicts(loo_persubj_seed_means)

    # A3: Cross-hospital (UCLA <-> TASMC) & Cross-annotator (L.G. sub-01..15 <-> D.E. sub-16..25)
    ied_hosp = ied_df["subject_id"].map(hospital_map)
    ied_ann = ied_df["subject_id"].map(annotator_map)
    cross_specs = [
        ("UCLA_to_TASMC", ied_hosp == "UCLA", ied_hosp == "TASMC"),
        ("TASMC_to_UCLA", ied_hosp == "TASMC", ied_hosp == "UCLA"),
        ("LG_to_DE", ied_ann == "LG", ied_ann == "DE"),
        ("DE_to_LG", ied_ann == "DE", ied_ann == "LG"),
    ]
    a3_cross = {}
    for label, tr_m, te_m in cross_specs:
        seed_ms = []
        for seed in SEEDS:
            tr_df = random_undersample_1to1(ied_df.loc[tr_m], random_state=seed)
            te_df = random_undersample_1to1(ied_df.loc[te_m], random_state=seed)
            model = make_falach_lgbm(random_state=seed)
            model.fit(tr_df[feat_cols], tr_df["label"].to_numpy(int))
            probs = model.predict_proba(te_df[feat_cols])[:, 1]
            seed_ms.append(_binary_metrics(te_df["label"].to_numpy(int), probs, thr=0.50))
        a3_cross[label] = _agg_seed_dicts(seed_ms)

    # A4: TreeSHAP & Gain feature importance (averaged over 5 folds of seed 42)
    shap_mean = (shap_accum / max(shap_count, 1)).sort_values(ascending=False)
    gain_mean = (gain_accum / max(shap_count, 1)).sort_values(ascending=False)
    a4_importance = [
        {
            "feature": f,
            "paper_name": FALACH_DISPLAY_NAMES[f],
            "shap_sum": float(shap_mean[f]),
            "gain": float(gain_mean[f]),
        }
        for f in shap_mean.index
    ]

    return {
        "n_pos_epochs": int((ied_df["label"] == 1).sum()),
        "n_neg_epochs_ied_ch": int((ied_df["label"] == 0).sum()),
        "A1_5fold_cv": a1_summary,
        "A2_loso_paper_global_1to1": a2_global,
        "A2_loso_strict_persubj_1to1": a2_persubj,
        "A3_cross_domain": a3_cross,
        "A4_feature_importance": a4_importance,
    }


def compute_full_loso_probs(all_df: pd.DataFrame) -> np.ndarray:
    """Train exact 1:1 LOSO models on IED-bearing channels (5 seeds) and score EVERY monopolar epoch.

    Returns array of shape ``(len(SEEDS), len(all_df))`` with out-of-subject predicted probabilities.
    """
    feat_cols = list(FALACH_FEATURES)
    all_subjs = sorted(all_df["subject_id"].unique())
    probs_all = np.zeros((len(SEEDS), len(all_df)), dtype=np.float32)

    ied_mask_global = all_df["is_ied_channel"].to_numpy(dtype=bool)
    subj_arr = all_df["subject_id"].to_numpy()
    X_all_df = all_df[feat_cols]

    for s_idx, seed in enumerate(SEEDS):
        t0 = time.perf_counter()
        for sid in all_subjs:
            te_mask = subj_arr == sid
            tr_pool_mask = ied_mask_global & (~te_mask)
            tr_df = random_undersample_1to1(all_df.loc[tr_pool_mask], random_state=seed)
            model = make_falach_lgbm(random_state=seed)
            model.fit(tr_df[feat_cols], tr_df["label"].to_numpy(int))
            probs_all[s_idx, te_mask] = model.predict_proba(X_all_df.loc[te_mask])[:, 1].astype(np.float32)
        print(f"  Full-recording LOSO scoring seed={seed} finished in {time.perf_counter()-t0:.1f}s", flush=True)

    return probs_all


def eval_regime_b(all_df: pd.DataFrame, probs_seeds: np.ndarray, total_dur_min: float) -> dict:
    """Regime B: Full unbalanced 250 ms epoch evaluation (B1: IED channels only, B2: all monopolar)."""
    out = {}
    for key, mask in [
        ("B1_ied_channels_only", all_df["is_ied_channel"].to_numpy(dtype=bool)),
        ("B2_all_monopolar_channels", np.ones(len(all_df), dtype=bool)),
    ]:
        y_true = all_df.loc[mask, "label"].to_numpy(dtype=int)
        n_pos = int(y_true.sum())
        n_neg = int((y_true == 0).sum())
        n_ch = int(all_df.loc[mask, ["subject_id", "chan_name"]].drop_duplicates().shape[0])

        rows_by_thr = []
        for thr in THRESHOLDS_PROB:
            seed_ms = []
            for s_idx in range(len(SEEDS)):
                m = _binary_metrics(y_true, probs_seeds[s_idx, mask], thr=thr)
                m["fp_per_min_ch_epochs"] = m["FP"] / total_dur_min
                seed_ms.append(m)
            agg = _agg_seed_dicts(seed_ms)
            rows_by_thr.append(
                {
                    "threshold": thr,
                    "TP_mean": float(np.mean([m["TP"] for m in seed_ms])),
                    "FP_mean": float(np.mean([m["FP"] for m in seed_ms])),
                    "FN_mean": float(np.mean([m["FN"] for m in seed_ms])),
                    **agg,
                }
            )
        out[key] = {
            "n_channels": n_ch,
            "n_epochs": int(len(y_true)),
            "n_pos_epochs": n_pos,
            "n_neg_epochs": n_neg,
            "pos_prevalence": float(n_pos / max(len(y_true), 1)),
            "by_threshold": rows_by_thr,
        }
    return out


def _eval_event_level_for_probs(
    df_sub: pd.DataFrame,
    probs_vec: np.ndarray,
    gt_map: dict[str, np.ndarray],
    dur_map: dict[str, float],
    thresholds: list[float],
    tol_sec: float,
    merge_window_sec: float,
) -> list[dict]:
    """Evaluate continuous event-level matching for a per-epoch probability vector."""
    total_dur_min = sum(dur_map.values()) / 60.0
    work = df_sub[["subject_id", "epoch_id", "onset_sec"]].copy()
    work["prob"] = probs_vec
    # Pre-group by subject & epoch_id -> max prob per (subject, epoch_id) speeds up threshold sweeps 100x!
    ep_max = (
        work.groupby(["subject_id", "epoch_id"], sort=True)
        .agg(onset_sec=("onset_sec", "first"), prob=("prob", "max"))
        .reset_index()
    )
    by_subj = {s: g.reset_index(drop=True) for s, g in ep_max.groupby("subject_id")}

    rows = []
    for thr in thresholds:
        tot_tp = tot_fn = tot_fp = 0
        s_recs = []
        for sid, gt_times in sorted(gt_map.items()):
            g = by_subj.get(sid)
            if g is None:
                pks = np.array([], dtype=np.float64)
            else:
                evs = aggregate_subject_epochs_to_events(
                    g, prob_col="prob", threshold=thr, merge_window_sec=merge_window_sec, window_sec=0.25
                )
                pks = evs["peak_sec"].to_numpy(dtype=np.float64) if not evs.empty else np.array([], dtype=np.float64)
            tp, fn, fp = match_events(pks, gt_times, tol_sec=tol_sec)
            tot_tp += tp
            tot_fn += fn
            tot_fp += fp
            if len(gt_times) > 0:
                s_recs.append(tp / len(gt_times))
        rec = tot_tp / max(tot_tp + tot_fn, 1)
        prec = tot_tp / max(tot_tp + tot_fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        rows.append(
            {
                "threshold": float(thr),
                "recall": float(rec),
                "mean_subj_recall": float(np.mean(s_recs)),
                "TP": int(tot_tp),
                "FN": int(tot_fn),
                "FP": int(tot_fp),
                "precision": float(prec),
                "F1": float(f1),
                "TP_per_min": float(tot_tp / total_dur_min),
                "FP_per_min": float(tot_fp / total_dur_min),
                "TP_to_FP": float(tot_tp / max(tot_fp, 1)),
                "FP_to_TP": float(tot_fp / max(tot_tp, 1)),
            }
        )
    return rows


def _eval_v4_event_level(
    v4_raw: pd.DataFrame,
    gt_map: dict[str, np.ndarray],
    dur_map: dict[str, float],
    thresholds: list[float],
    tol_sec: float,
) -> list[dict]:
    total_dur_min = sum(dur_map.values()) / 60.0
    cfg = DetectorConfig(floor_score=0.20, min_channels=1)
    scored_all = rescore_candidates(v4_raw, cfg, apply_filters=False)
    by_subj = {s: g for s, g in scored_all.groupby("subject_id")}
    rows = []
    for thr in thresholds:
        tot_tp = tot_fn = tot_fp = 0
        s_recs = []
        for sid, gt_times in sorted(gt_map.items()):
            g = by_subj.get(sid)
            if g is None:
                pks = np.array([], dtype=np.float64)
            else:
                pks = g.loc[g["confidence_score"] >= thr, "peak_sec"].to_numpy(dtype=np.float64)
            tp, fn, fp = match_events(pks, gt_times, tol_sec=tol_sec)
            tot_tp += tp
            tot_fn += fn
            tot_fp += fp
            if len(gt_times) > 0:
                s_recs.append(tp / len(gt_times))
        rec = tot_tp / max(tot_tp + tot_fn, 1)
        prec = tot_tp / max(tot_tp + tot_fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        rows.append(
            {
                "threshold": float(thr),
                "recall": float(rec),
                "mean_subj_recall": float(np.mean(s_recs)),
                "TP": int(tot_tp),
                "FN": int(tot_fn),
                "FP": int(tot_fp),
                "precision": float(prec),
                "F1": float(f1),
                "TP_per_min": float(tot_tp / total_dur_min),
                "FP_per_min": float(tot_fp / total_dur_min),
                "TP_to_FP": float(tot_tp / max(tot_fp, 1)),
                "FP_to_TP": float(tot_fp / max(tot_tp, 1)),
            }
        )
    return rows


def _matched_recall_table(curve_rows: list[dict], targets: Sequence[float]) -> dict[str, dict | None]:
    out = {}
    for target in targets:
        ok = [r for r in curve_rows if r["recall"] >= target]
        out[f"R{int(round(target * 100))}"] = min(ok, key=lambda r: r["FP_per_min"]) if ok else None
    return out


def eval_regime_c(
    all_df: pd.DataFrame,
    probs_seeds: np.ndarray,
    v4_raw: pd.DataFrame,
    gt_map: dict[str, np.ndarray],
    dur_map: dict[str, float],
) -> dict:
    """Regime C: Continuous event-level comparison of Falach LOSO vs. v4 at +/-0.25s and +/-0.50s."""
    # Use seed 42 (canonical single model matching final_pipeline.ipynb) AND mean probability across 5 seeds
    prob_seed42 = probs_seeds[0]
    prob_ens5 = probs_seeds.mean(axis=0)

    dense_falach_thrs = sorted(
        set(
            list(THRESHOLDS_PROB)
            + list(np.round(np.linspace(0.05, 0.99, 95), 3))
            + [0.985, 0.992, 0.995, 0.998]
        )
    )
    dense_v4_thrs = sorted(set([0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85] + list(np.round(np.linspace(0.20, 0.94, 75), 3))))

    res = {}
    for tol in (0.25, 0.50):
        tkey = f"tol_{int(round(tol * 100)):02d}"
        # 1) Falach LOSO all monopolar, merge=0.20s (seed 42 canonical + 5-seed mean)
        f_all_s42_m20 = _eval_event_level_for_probs(all_df, prob_seed42, gt_map, dur_map, dense_falach_thrs, tol, merge_window_sec=0.20)
        # Also check 5-seed average of per-threshold metrics at THRESHOLDS_PROB
        f_all_5seed_by_thr = []
        for thr in THRESHOLDS_PROB:
            s_rows = [
                _eval_event_level_for_probs(all_df, probs_seeds[i], gt_map, dur_map, [thr], tol, merge_window_sec=0.20)[0]
                for i in range(len(SEEDS))
            ]
            f_all_5seed_by_thr.append(
                {
                    "threshold": thr,
                    **{
                        k: float(np.mean([r[k] for r in s_rows]))
                        for k in ("recall", "mean_subj_recall", "precision", "F1", "TP_per_min", "FP_per_min", "TP_to_FP", "FP_to_TP")
                    },
                    "FP_per_min_std": float(np.std([r["FP_per_min"] for r in s_rows])),
                    "recall_std": float(np.std([r["recall"] for r in s_rows])),
                }
            )
        # 2) Falach LOSO all monopolar, merge=0.26s (merges adjacent 250ms bins for fair spike-boundary handling)
        f_all_s42_m26 = _eval_event_level_for_probs(all_df, prob_seed42, gt_map, dur_map, dense_falach_thrs, tol, merge_window_sec=0.26)
        # 3) Falach LOSO all monopolar, 5-seed ensemble probability, merge=0.20s
        f_all_ens_m20 = _eval_event_level_for_probs(all_df, prob_ens5, gt_map, dur_map, dense_falach_thrs, tol, merge_window_sec=0.20)
        # 4) Falach LOSO IED-bearing channels only (oracle channel subset, merge=0.20s)
        ied_m = all_df["is_ied_channel"].to_numpy(dtype=bool)
        f_ied_s42_m20 = _eval_event_level_for_probs(all_df.loc[ied_m], prob_seed42[ied_m], gt_map, dur_map, dense_falach_thrs, tol, merge_window_sec=0.20)
        # 5) Unsupervised v4 detector
        v4_curve = _eval_v4_event_level(v4_raw, gt_map, dur_map, dense_v4_thrs, tol)

        res[tkey] = {
            "falach_all_5seed_by_thr": f_all_5seed_by_thr,
            "falach_all_s42_m20_by_thr": [r for r in f_all_s42_m20 if r["threshold"] in THRESHOLDS_PROB],
            "falach_all_s42_m26_by_thr": [r for r in f_all_s42_m26 if r["threshold"] in THRESHOLDS_PROB],
            "falach_ied_s42_m20_by_thr": [r for r in f_ied_s42_m20 if r["threshold"] in THRESHOLDS_PROB],
            "v4_by_thr": [r for r in v4_curve if r["threshold"] in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)],
            "matched_recall": {
                "v4": _matched_recall_table(v4_curve, MATCH_RECALL_TARGETS),
                "falach_all_m20_seed42": _matched_recall_table(f_all_s42_m20, MATCH_RECALL_TARGETS),
                "falach_all_m26_seed42": _matched_recall_table(f_all_s42_m26, MATCH_RECALL_TARGETS),
                "falach_all_m20_ens5": _matched_recall_table(f_all_ens_m20, MATCH_RECALL_TARGETS),
                "falach_ied_only_m20": _matched_recall_table(f_ied_s42_m20, MATCH_RECALL_TARGETS),
            },
            "max_f1": {
                "v4": max(v4_curve, key=lambda r: r["F1"]),
                "falach_all_m20_seed42": max(f_all_s42_m20, key=lambda r: r["F1"]),
                "falach_all_m26_seed42": max(f_all_s42_m26, key=lambda r: r["F1"]),
                "falach_all_m20_ens5": max(f_all_ens_m20, key=lambda r: r["F1"]),
                "falach_ied_only_m20": max(f_ied_s42_m20, key=lambda r: r["F1"]),
            },
        }
    return res


def main() -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    recs = discover_recordings(BIDS_ROOT)
    bids_disp = BidsEventsDisplayer(window_sec=0.3)

    gt_map: dict[str, np.ndarray] = {}
    dur_map: dict[str, float] = {}
    hospital_map: dict[str, str] = {}
    annotator_map: dict[str, str] = {}

    for info in recs:
        rec = load_recording(info)
        gt = bids_disp.get_candidates(rec)
        gt_map[rec.subject_id] = (gt["onset_sec"] + gt["duration_sec"] / 2.0).to_numpy(float) if not gt.empty else np.array([])
        dur_map[rec.subject_id] = float(rec.duration_sec)
        jfiles = list(info.path.parent.glob("*_ieeg.json"))
        lf = json.loads(jfiles[0].read_text()).get("PowerLineFrequency", 50) if jfiles else 50
        hospital_map[rec.subject_id] = "TASMC" if lf == 50 else "UCLA"
        snum = int(rec.subject_id.split("-")[1])
        # Paper 1 p. 4: L.G. reviewed 15 MTL patients (sub-01..15); D.E. reviewed 10 full-montage UCLA patients (sub-16..25)
        annotator_map[rec.subject_id] = "LG" if snum <= 15 else "DE"

    total_dur_min = sum(dur_map.values()) / 60.0
    total_gt = sum(len(v) for v in gt_map.values())
    print(f"Dataset: {len(recs)} BIDS subjects | {total_dur_min:.1f} min | {total_gt} expert IEDs", flush=True)

    cfg = FalachConfig(apply_filters=False)
    all_df = load_or_extract_epochs(recs, cfg)
    ied_df = all_df.loc[all_df["is_ied_channel"]].reset_index(drop=True)

    print("\n--- Running Regime A (1:1 Balanced Evaluation, 5 seeds) ---", flush=True)
    reg_a = eval_regime_a(ied_df, hospital_map, annotator_map)
    for tag, d in [
        ("A1 5-Fold CV (Paper: Acc 94.3, Prec 94.4, Sens 94.3, Spec 94.4, F1 94.3, ROC 94.3, PR 91.8)", reg_a["A1_5fold_cv"]),
        ("A2 LOSO Paper Global 1:1 (Paper: Acc 91.2, Prec 91.2, Sens 86.7, Spec 93.1, F1 87.5, ROC 89.9, PR 85.1)", reg_a["A2_loso_paper_global_1to1"]),
        ("A2 LOSO Strict Per-Subj 1:1", reg_a["A2_loso_strict_persubj_1to1"]),
    ]:
        print(f"\n{tag}:")
        print(
            f"  Acc={100*d['accuracy']['mean']:.1f}±{100*d['accuracy']['std']:.1f}% | "
            f"Prec={100*d['precision']['mean']:.1f}±{100*d['precision']['std']:.1f}% | "
            f"Sens={100*d['sensitivity']['mean']:.1f}±{100*d['sensitivity']['std']:.1f}% | "
            f"Spec={100*d['specificity']['mean']:.1f}±{100*d['specificity']['std']:.1f}% | "
            f"F1={100*d['f1']['mean']:.1f}±{100*d['f1']['std']:.1f}%"
        )
        print(
            f"  ROC-AUC(hard)={100*d['roc_auc_hard']['mean']:.1f}% (prob={100*d['roc_auc_prob']['mean']:.1f}%) | "
            f"PR-AUC(hard)={100*d['pr_auc_hard']['mean']:.1f}% (prob={100*d['pr_auc_prob']['mean']:.1f}%)"
        )
    print("\nA3 Cross-Hospital / Cross-Annotator (1:1 balanced):")
    for k, d in reg_a["A3_cross_domain"].items():
        print(f"  {k:16s}: Acc={100*d['accuracy']['mean']:.1f}±{100*d['accuracy']['std']:.1f}% | Prec={100*d['precision']['mean']:.1f}% | Sens={100*d['sensitivity']['mean']:.1f}% | Spec={100*d['specificity']['mean']:.1f}% | F1={100*d['f1']['mean']:.1f}%")
    print("\nA4 Top TreeSHAP Features (Paper Fig 3D order: ptp amp, entropy, kaiser 1 std, kaiser 2 std, hjorth complexity...):")
    for rank, item in enumerate(reg_a["A4_feature_importance"], 1):
        print(f"  {rank:2d}. {item['paper_name']:18s} ({item['feature']:28s}) | SHAP={item['shap_sum']:8.1f} | Gain={item['gain']:8.1f}")

    print("\n--- Computing Full-Recording 25-Fold LOSO Probabilities (5 seeds) ---", flush=True)
    probs_seeds = compute_full_loso_probs(all_df)

    print("\n--- Running Regime B (Full Unbalanced 250ms Epochs, No Test Under-Sampling) ---", flush=True)
    reg_b = eval_regime_b(all_df, probs_seeds, total_dur_min)
    for k in ("B1_ied_channels_only", "B2_all_monopolar_channels"):
        info_b = reg_b[k]
        print(f"\n{k}: {info_b['n_channels']} ch | {info_b['n_epochs']:,} epochs ({info_b['n_pos_epochs']:,} pos, {100*info_b['pos_prevalence']:.2f}% prevalence)")
        for r in info_b["by_threshold"]:
            print(
                f"  thr={r['threshold']:.2f}: Acc={100*r['accuracy']['mean']:.2f}% | Prec={100*r['precision']['mean']:5.2f}% | "
                f"Rec={100*r['sensitivity']['mean']:5.2f}% | Spec={100*r['specificity']['mean']:6.2f}% | "
                f"F1={100*r['f1']['mean']:5.2f}% | ROC={100*r['roc_auc_prob']['mean']:5.2f}% | PR={100*r['pr_auc_prob']['mean']:5.2f}% | "
                f"FP={r['FP_mean']:8.0f} ({r['fp_per_min_ch_epochs']['mean']:6.1f} ch-ep/min)"
            )

    print("\n--- Running Regime C (Continuous Event-Level LOSO vs. Unsupervised v4) ---", flush=True)
    v4_raw = load_or_extract_v4(recs)
    reg_c = eval_regime_c(all_df, probs_seeds, v4_raw, gt_map, dur_map)
    for tkey in ("tol_25", "tol_50"):
        print(f"\n=== Regime C ({tkey}) — Falach All-Monopolar 5-Seed Mean by Threshold (merge=0.20s) ===")
        for r in reg_c[tkey]["falach_all_5seed_by_thr"]:
            print(
                f"  thr={r['threshold']:.2f}: Rec={100*r['recall']:5.1f}% (Subj {100*r['mean_subj_recall']:5.1f}%) | "
                f"Prec={100*r['precision']:5.1f}% | F1={r['F1']:.3f} | TP/m={r['TP_per_min']:4.1f} | "
                f"FP/m={r['FP_per_min']:6.1f}±{r['FP_per_min_std']:4.1f} | TP:FP={r['TP_to_FP']:.2f}"
            )
        print(f"\n=== Regime C ({tkey}) — Matched-Recall Comparison (FP/min & Precision) ===")
        for mname, mdict in reg_c[tkey]["matched_recall"].items():
            mf1 = reg_c[tkey]["max_f1"][mname]["F1"]
            parts = []
            for rk in ("R95", "R92", "R90", "R85", "R80", "R75", "R68"):
                pt = mdict[rk]
                parts.append(f"{rk}:{pt['FP_per_min']:5.1f}({100*pt['precision']:4.1f}%)" if pt else f"{rk}:  N/A")
            print(f"  {mname:22s} | MaxF1={mf1:.3f} | " + " | ".join(parts))

    summary = {
        "dataset": {"n_subjects": len(recs), "total_dur_min": total_dur_min, "total_gt_events": total_gt},
        "regime_a": reg_a,
        "regime_b": reg_b,
        "regime_c": reg_c,
    }
    RESULTS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON results to {RESULTS_JSON}", flush=True)


if __name__ == "__main__":
    main()
