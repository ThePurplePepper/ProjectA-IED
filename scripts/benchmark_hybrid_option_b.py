"""Benchmark Option B Two-Stage Hybrid (v4 proposer + Regularized LightGBM) on Monopolar & Bipolar BIDS.

Evaluates:
  - Monopolar & Bipolar montages on all 25 BIDS subjects (76.7 min, 853 expert IEDs):
      * v4 Unsupervised baseline (Monopolar & Bipolar)
      * Option B Hybrid Regularized LightGBM (Monopolar & Bipolar, 35 features, zero leakable whole-channel stats)
  - 25-fold LOSO (unseen patient) AND 5-fold Stratified CV
  - Continuous event-level matching (+/-0.25 s and +/-0.50 s): Max F1, Max F2, @0.50, @0.80,
    and Matched-Recall FP/min at R90, R85, R80, R75
  - TreeSHAP & Gain feature importance (and grouped contribution: Falach 12 vs v4 temporal vs Cross-channel)
  - 5-Minute Rambam Patient 3 firing-rate estimation for v4 & Hybrid (both Monopolar & Bipolar)

Run with:
    .venv/Scripts/python.exe scripts/benchmark_hybrid_option_b.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_detector_bids import match_events  # noqa: E402

from ied_detector.data_loader import RecordingInfo, discover_recordings, load_recording  # noqa: E402
from ied_detector.detector import DetectorConfig, rescore_candidates  # noqa: E402
from ied_detector.displayer import BidsEventsDisplayer  # noqa: E402
from ied_detector.hybrid_lgbm import (  # noqa: E402
    CROSS_CHANNEL_COLS,
    FALACH_12_EPOCH_COLS,
    HYBRID_FEATURE_COLS,
    V4_TEMPORAL_COLS,
    extract_hybrid_candidates,
    make_hybrid_lgbm,
)

BIDS_ROOT = Path("data/public_bids/ieeg_ieds_bids")
RAMBAM_PATH = Path("data/rambam/Patient3_ieeg_20260716_025051.parquet")
CACHE_DIR = Path(".cache")
RESULTS_JSON = CACHE_DIR / "hybrid_option_b_results.json"
FEAT_COLS = list(HYBRID_FEATURE_COLS)
RAMBAM_DUR_SEC = 300.0


def label_candidates_greedy(peaks: np.ndarray, gt_times: np.ndarray, tol_sec: float = 0.25) -> np.ndarray:
    """Greedy 1-to-1 nearest labeling (matches match_events exact semantics)."""
    labels = np.zeros(len(peaks), dtype=np.int8)
    if len(peaks) == 0 or len(gt_times) == 0:
        return labels
    order = np.argsort(peaks)
    p_sorted = peaks[order]
    used = np.zeros(len(p_sorted), dtype=bool)
    for t in np.sort(gt_times):
        idx = int(np.searchsorted(p_sorted, t))
        best_j = -1
        best_d = tol_sec + 1.0
        for j in (idx - 1, idx, idx + 1):
            if 0 <= j < len(p_sorted) and not used[j]:
                d = abs(float(p_sorted[j] - t))
                if d <= tol_sec and d < best_d:
                    best_d = d
                    best_j = j
        if best_j >= 0:
            used[best_j] = True
            labels[order[best_j]] = 1
    return labels


def load_or_extract_bids_montage(
    recs: list[RecordingInfo],
    gt_map: dict[str, np.ndarray],
    *,
    bipolar: bool,
) -> pd.DataFrame:
    tag = "bipolar" if bipolar else "monopolar"
    cache_path = CACHE_DIR / f"hybrid_bids_{tag}.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"Loaded cached {tag} hybrid candidates: {len(df):,} peaks ({df['label'].sum():,} pos)", flush=True)
        return df

    t0 = time.perf_counter()
    cfg = DetectorConfig(floor_score=0.20, bipolar=bipolar)
    parts: list[pd.DataFrame] = []
    for idx, info in enumerate(recs, 1):
        rec = load_recording(info)
        df = extract_hybrid_candidates(rec, cfg)
        if df.empty:
            continue
        # Compute exact v4 baseline confidence score on these same peaks
        scored_v4 = rescore_candidates(df, cfg, apply_filters=False)
        df["v4_score"] = scored_v4["confidence_score"].to_numpy(dtype=np.float32)
        df["label"] = label_candidates_greedy(df["peak_sec"].to_numpy(dtype=np.float64), gt_map[info.subject_id], tol_sec=0.25)
        # Drop nested object columns for compact parquet cache
        drop_cols = [c for c in ("channels", "channel_scores") if c in df.columns]
        parts.append(df.drop(columns=drop_cols))
        if idx % 5 == 0 or idx == len(recs):
            print(f"  [BIDS {tag}] {idx:2d}/{len(recs)} subjects ({time.perf_counter()-t0:.1f}s)", flush=True)

    full = pd.concat(parts, ignore_index=True)
    for col in FEAT_COLS:
        full[col] = full[col].astype(np.float32)
    full.to_parquet(cache_path, index=False)
    print(f"Extracted & cached {len(full):,} {tag} peaks ({full['label'].sum():,} pos) -> {cache_path}", flush=True)
    return full


def load_or_extract_rambam_montage(*, bipolar: bool) -> pd.DataFrame:
    tag = "bipolar" if bipolar else "monopolar"
    cache_path = CACHE_DIR / f"hybrid_rambam_p3_5min_{tag}.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"Loaded cached 5-min Rambam {tag} candidates: {len(df):,} peaks", flush=True)
        return df

    t0 = time.perf_counter()
    info = RecordingInfo(subject_id="rambam", recording_id=RAMBAM_PATH.stem, path=RAMBAM_PATH)
    rec = load_recording(info)
    cfg = DetectorConfig(floor_score=0.20, bipolar=bipolar, line_freq=50.0)
    df = extract_hybrid_candidates(rec, cfg, tmin=0.0, tmax=RAMBAM_DUR_SEC)
    scored_v4 = rescore_candidates(df, cfg, apply_filters=False)
    df["v4_score"] = scored_v4["confidence_score"].to_numpy(dtype=np.float32)
    drop_cols = [c for c in ("channels", "channel_scores") if c in df.columns]
    df = df.drop(columns=drop_cols)
    for col in FEAT_COLS:
        df[col] = df[col].astype(np.float32)
    df.to_parquet(cache_path, index=False)
    print(f"Extracted & cached {len(df):,} Rambam 5-min {tag} peaks ({time.perf_counter()-t0:.1f}s)", flush=True)
    return df


def eval_event_curve(
    df: pd.DataFrame,
    scores: np.ndarray,
    gt_map: dict[str, np.ndarray],
    dur_map: dict[str, float],
    *,
    tol_sec: float = 0.25,
) -> dict:
    total_dur_min = sum(dur_map.values()) / 60.0
    subjs = df["subject_id"].to_numpy()
    peaks = df["peak_sec"].to_numpy(dtype=np.float64)
    by_subj = {s: (peaks[subjs == s], scores[subjs == s]) for s in gt_map}

    thrs = sorted(
        set(
            [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
            + [round(x, 2) for x in np.linspace(0.50, 0.96, 47)]
            + [0.97, 0.98, 0.99]
        )
    )

    sweep = []
    for thr in thrs:
        tot_tp = tot_fn = tot_fp = 0
        s_recs = []
        for sid, gt in sorted(gt_map.items()):
            pks, sc = by_subj[sid]
            sel_pks = pks[sc >= thr]
            tp, fn, fp = match_events(sel_pks, gt, tol_sec)
            tot_tp += tp
            tot_fn += fn
            tot_fp += fp
            if len(gt) > 0:
                s_recs.append(tp / len(gt))
        rec = tot_tp / max(tot_tp + tot_fn, 1)
        prec = tot_tp / max(tot_tp + tot_fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        f2 = 5 * prec * rec / max(4 * prec + rec, 1e-12)
        sweep.append(
            {
                "threshold": float(thr),
                "recall": float(rec),
                "mean_subj_recall": float(np.mean(s_recs)) if s_recs else 0.0,
                "precision": float(prec),
                "f1": float(f1),
                "f2": float(f2),
                "TP": int(tot_tp),
                "FP": int(tot_fp),
                "FN": int(tot_fn),
                "tp_per_min": float(tot_tp / total_dur_min),
                "fp_per_min": float(tot_fp / total_dur_min),
            }
        )

    def _at(t: float) -> dict:
        return min(sweep, key=lambda r: abs(r["threshold"] - t))

    matched = {}
    for target in (0.90, 0.85, 0.80, 0.75):
        elig = [r for r in sweep if r["recall"] >= target]
        matched[f"R{int(target * 100)}"] = min(elig, key=lambda r: r["fp_per_min"]) if elig else max(sweep, key=lambda r: r["recall"])

    return {
        "cand_roc_auc": float(roc_auc_score(df["label"].to_numpy(int), scores)),
        "cand_pr_auc": float(average_precision_score(df["label"].to_numpy(int), scores)),
        "thr_0.50": _at(0.50),
        "thr_0.80": _at(0.80),
        "max_f1": max(sweep, key=lambda r: r["f1"]),
        "max_f2": max(sweep, key=lambda r: r["f2"]),
        "matched_recall": matched,
    }


def eval_rambam_rates(ram_df: pd.DataFrame, scores: np.ndarray, loso_ev: dict) -> dict:
    dur_min = RAMBAM_DUR_SEC / 60.0
    specs = [
        ("thr_0.50", 0.50),
        ("thr_0.80", 0.80),
        ("bids_R80_thr", float(loso_ev["matched_recall"]["R80"]["threshold"])),
        ("bids_maxF1_thr", float(loso_ev["max_f1"]["threshold"])),
    ]
    out: dict = {
        "n_candidates_floor": int(len(ram_df)),
        "duration_min": dur_min,
        "bids_R80_threshold": float(loso_ev["matched_recall"]["R80"]["threshold"]),
        "bids_maxF1_threshold": float(loso_ev["max_f1"]["threshold"]),
    }
    for name, thr in specs:
        n_ev = int((scores >= thr).sum())
        out[name] = {"threshold": thr, "events_per_min": float(n_ev / dur_min), "n_events": n_ev}
    return out


def evaluate_montage(
    bids_df: pd.DataFrame,
    ram_df: pd.DataFrame,
    gt_map: dict[str, np.ndarray],
    dur_map: dict[str, float],
    label: str,
) -> dict:
    X = bids_df[FEAT_COLS]
    y = bids_df["label"].to_numpy(int)
    subjs = bids_df["subject_id"].to_numpy()
    all_subjs = sorted(bids_df["subject_id"].unique())
    v4_scores = bids_df["v4_score"].to_numpy(dtype=np.float64)

    # 1. 25-fold LOSO
    loso_probs = np.zeros(len(bids_df), dtype=np.float64)
    shap_accum = np.zeros(len(FEAT_COLS), dtype=np.float64)
    gain_accum = np.zeros(len(FEAT_COLS), dtype=np.float64)

    for sid in all_subjs:
        te_m = subjs == sid
        tr_m = ~te_m
        model = make_hybrid_lgbm(random_state=42, n_jobs=4)
        model.fit(X.loc[tr_m], y[tr_m])
        loso_probs[te_m] = model.predict_proba(X.loc[te_m])[:, 1]
        contrib = np.asarray(model.predict(X.loc[te_m], pred_contrib=True), dtype=np.float64)
        shap_accum += np.sum(np.abs(contrib[:, :-1]), axis=0)
        gain_accum += model.booster_.feature_importance(importance_type="gain")

    # 2. 5-fold Stratified CV (to check CV vs LOSO gap without leakable channel features!)
    cv5_probs = np.zeros(len(bids_df), dtype=np.float64)
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=15)
    for tr, te in kf.split(X, y):
        model = make_hybrid_lgbm(random_state=42, n_jobs=4)
        model.fit(X.iloc[tr], y[tr])
        cv5_probs[te] = model.predict_proba(X.iloc[te])[:, 1]

    # 3. Full 25-subject model for 5-min Rambam Patient 3 firing-rate check
    full_model = make_hybrid_lgbm(random_state=42, n_jobs=4)
    full_model.fit(X, y)
    ram_hybrid_probs = full_model.predict_proba(ram_df[FEAT_COLS])[:, 1]
    ram_v4_scores = ram_df["v4_score"].to_numpy(dtype=np.float64)

    v4_ev25 = eval_event_curve(bids_df, v4_scores, gt_map, dur_map, tol_sec=0.25)
    v4_ev50 = eval_event_curve(bids_df, v4_scores, gt_map, dur_map, tol_sec=0.50)
    hyb_loso_ev25 = eval_event_curve(bids_df, loso_probs, gt_map, dur_map, tol_sec=0.25)
    hyb_loso_ev50 = eval_event_curve(bids_df, loso_probs, gt_map, dur_map, tol_sec=0.50)
    hyb_cv5_ev25 = eval_event_curve(bids_df, cv5_probs, gt_map, dur_map, tol_sec=0.25)

    # Feature importance breakdown by family
    shap_series = pd.Series(shap_accum / max(shap_accum.sum(), 1e-12) * 100.0, index=FEAT_COLS).sort_values(ascending=False)
    gain_series = pd.Series(gain_accum / max(gain_accum.sum(), 1e-12) * 100.0, index=FEAT_COLS)

    def _fam(col: str) -> str:
        if col in FALACH_12_EPOCH_COLS:
            return "falach_12"
        if col in V4_TEMPORAL_COLS:
            return "v4_temporal"
        return "cross_channel"

    fam_shap = {
        "falach_12_pct": float(sum(shap_series[c] for c in FALACH_12_EPOCH_COLS)),
        "v4_temporal_pct": float(sum(shap_series[c] for c in V4_TEMPORAL_COLS)),
        "cross_channel_pct": float(sum(shap_series[c] for c in CROSS_CHANNEL_COLS)),
    }
    top_feats = [
        {"feature": f, "family": _fam(f), "shap_pct": float(shap_series[f]), "gain_pct": float(gain_series[f])}
        for f in shap_series.index[:15]
    ]

    print(f"\n=== {label.upper()} SUMMARY (LOSO +/-0.25 s, 853 expert IEDs) ===", flush=True)
    for name, ev in [("v4 (unsupervised)", v4_ev25), ("Hybrid Option B (LOSO)", hyb_loso_ev25), ("Hybrid Option B (5-fold CV)", hyb_cv5_ev25)]:
        mf, m50, m80 = ev["max_f1"], ev["thr_0.50"], ev["thr_0.80"]
        r90, r85, r80, r75 = [ev["matched_recall"][k] for k in ("R90", "R85", "R80", "R75")]
        print(
            f"  {name:28s} | candPR={ev['cand_pr_auc']*100:5.1f}% | "
            f"maxF1={mf['f1']*100:5.1f}% (t={mf['threshold']:.2f}, R={mf['recall']*100:4.1f}, P={mf['precision']*100:4.1f}, FP/m={mf['fp_per_min']:4.1f}) | "
            f"@0.50 F1={m50['f1']*100:4.1f}% FP/m={m50['fp_per_min']:4.1f} | "
            f"FP/m: R90={r90['fp_per_min']:4.1f} R85={r85['fp_per_min']:4.1f} R80={r80['fp_per_min']:4.1f} R75={r75['fp_per_min']:4.1f}",
            flush=True,
        )
    print(f"  TreeSHAP family share: Falach-12={fam_shap['falach_12_pct']:.1f}% | v4-temporal={fam_shap['v4_temporal_pct']:.1f}% | Cross-channel={fam_shap['cross_channel_pct']:.1f}%", flush=True)
    print("  Top 8 features (TreeSHAP %):", ", ".join(f"{x['feature']} ({x['shap_pct']:.1f}%)" for x in top_feats[:8]), flush=True)

    return {
        "n_candidates": int(len(bids_df)),
        "n_pos_candidates": int(y.sum()),
        "stage1_recall_ceiling": float(y.sum() / max(sum(len(v) for v in gt_map.values()), 1)),
        "v4_event_tol25": v4_ev25,
        "v4_event_tol50": v4_ev50,
        "hybrid_loso_event_tol25": hyb_loso_ev25,
        "hybrid_loso_event_tol50": hyb_loso_ev50,
        "hybrid_cv5_event_tol25": hyb_cv5_ev25,
        "shap_family_pct": fam_shap,
        "top_features": top_feats,
        "rambam_5min_v4": eval_rambam_rates(ram_df, ram_v4_scores, v4_ev25),
        "rambam_5min_hybrid": eval_rambam_rates(ram_df, ram_hybrid_probs, hyb_loso_ev25),
    }


def main() -> None:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(exist_ok=True)
    recs = discover_recordings(BIDS_ROOT)
    bids_disp = BidsEventsDisplayer(window_sec=0.3)
    gt_map: dict[str, np.ndarray] = {}
    dur_map: dict[str, float] = {}
    for info in recs:
        rec = load_recording(info)
        dur_map[info.subject_id] = float(rec.duration_sec)
        gt = bids_disp.get_candidates(rec)
        gt_map[info.subject_id] = (gt["onset_sec"] + gt["duration_sec"] / 2.0).to_numpy(float) if not gt.empty else np.array([])

    print(f"BIDS: {len(recs)} subjects, {sum(len(v) for v in gt_map.values())} expert IEDs, {sum(dur_map.values())/60:.2f} min", flush=True)

    mono_bids = load_or_extract_bids_montage(recs, gt_map, bipolar=False)
    bip_bids = load_or_extract_bids_montage(recs, gt_map, bipolar=True)
    mono_ram = load_or_extract_rambam_montage(bipolar=False)
    bip_ram = load_or_extract_rambam_montage(bipolar=True)

    res = {
        "meta": {
            "n_features": len(FEAT_COLS),
            "feature_cols": FEAT_COLS,
            "falach_12_cols": list(FALACH_12_EPOCH_COLS),
            "v4_temporal_cols": list(V4_TEMPORAL_COLS),
            "cross_channel_cols": list(CROSS_CHANNEL_COLS),
        },
        "monopolar": evaluate_montage(mono_bids, mono_ram, gt_map, dur_map, "monopolar"),
        "bipolar": evaluate_montage(bip_bids, bip_ram, gt_map, dur_map, "bipolar"),
    }
    RESULTS_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Option B benchmark results -> {RESULTS_JSON} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
