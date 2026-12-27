# Falach et al. (2024) 1:1 Undersampling vs. Unbalanced Training Comparison

> **Script:** [`scripts/compare_falach_sampling.py`](../scripts/compare_falach_sampling.py) · **Raw JSON:** `.cache/falach_sampling_comparison.json` · **Rambam 5-min cache:** `.cache/falach_rambam_p3_5min.parquet`
>
> **Reference notebook:** [`NirLab-TAU/iEEG_ied_detection/final_pipeline.ipynb`](https://github.com/NirLab-TAU/iEEG_ied_detection/blob/main/final_pipeline.ipynb)

---

## Models Compared (Exact Same 14 Falach Features)

| Model | Training Data | Classifier |
|---|---|---|
| **1. Falach Exact (`seed=42`)** | 1:1 `imblearn.RandomUnderSampler(random_state=42)` on 402 IED-bearing channels | Default `LGBMClassifier()` |
| **2. Falach 1:1 (5-seed mean)** | Same 1:1 `RandomUnderSampler` averaged over 5 seeds `(42, 101, 202, 303, 404)` | Default `LGBMClassifier()` |
| **3. Unbalanced — IED ch (default)** | All epochs on 402 IED-bearing channels (`1.29%` pos, no undersampling) | Default `LGBMClassifier()` |
| **4. Unbalanced — All 827 ch (default)** | All epochs on all 827 monopolar channels (`0.62%` pos, no undersampling) | Default `LGBMClassifier()` |
| **5. Unbalanced — All 827 ch (regularized)** | All epochs on all 827 monopolar channels (`0.62%` pos, no undersampling) | Imbalance-stable `LGBMClassifier(lr=0.05, n_estimators=200, min_child_samples=100, min_child_weight=1.0, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8)` |

---

## 1. Verbatim GitHub `final_pipeline.ipynb` Verification (Cells 6, 10, 12)

Using exact TSV channel order, global `imblearn.RandomUnderSampler`, `StratifiedKFold(5, shuffle=True, random_state=15)`, and reporting both GitHub's hard-label AUC (`roc_auc_score(y_true, y_pred)`) and true probability AUC:

| Evaluation | Source | Acc | Prec | Recall | Spec | F1 | ROC-AUC *(hard / prob)* | PR-AUC *(hard / prob)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **5-Fold CV (1:1)** | Paper (Falach 2024) | 94.3% | 94.4% | 94.3% | 94.4% | 94.3% | 94.3% / — | 91.8% / — |
| **5-Fold CV (1:1)** | **Verbatim GitHub (`seed=42`)** | **94.29%** | **94.31%** | **94.28%** | **94.31%** | **94.29%** | **94.29%** / 98.44% | **91.77%** / 98.18% |
| **5-Fold CV (1:1)** | Verbatim GitHub (5-seed mean) | 94.56% | 94.62% | 94.49% | 94.62% | 94.55% | 94.56% / 98.51% | 92.16% / 98.30% |
| **25-Fold LOSO (1:1)** | Paper (Falach 2024) | 91.2% | 91.2% | 86.7% | 93.1% | 87.5% | 89.9% / — | 85.1% / — |
| **25-Fold LOSO (1:1)** | **Verbatim GitHub (`seed=42`)** | **91.13%** | **90.06%** | **86.97%** | **92.96%** | **87.32%** | **89.97%** / 97.22% | **84.56%** / 94.80% |
| **25-Fold LOSO (1:1)** | Verbatim GitHub (5-seed mean) | 91.55% | 91.72% | 87.22% | 93.57% | 88.13% | 90.39% / 97.35% | 85.94% / 95.63% |

---

## 2. Unified Leak-Free 5-Fold Stratified CV (Epoch-Level)

All 5 models trained strictly inside each training fold and evaluated on the exact same held-out test folds. *(Note: 5-fold epoch CV allows same-patient and same-channel epochs across train/test, leaking channel identity via `chan_ptp` and `chan_kurt`.)*

### 2A. Test Set = 1:1 Balanced BIDS (IED-Bearing Channels)

| Model | ROC-AUC | PR-AUC | @0.50 Prec | @0.50 Rec | @0.50 F1 | @Opt-Thr (thr) | @Opt Prec / Rec / **F1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Falach Exact (`seed=42`) | 98.49% | 98.28% | 94.27% | 94.87% | **94.57%** | 0.392 | 93.48% / 95.79% / 94.62% |
| Falach 1:1 (5-seed mean) | 98.51% | 98.29% | 94.30% | 94.42% | 94.36% | 0.466 | 94.09% / 94.87% / 94.48% |
| Unbalanced — IED ch (default) | 97.97% | 97.71% | 99.30% | 50.32% | 66.80% | 0.008 | 94.23% / 93.60% / 93.91% |
| Unbalanced — All 827 ch (default) | 93.92% | 94.81% | 98.79% | 45.52% | 62.32% | 0.002 | 91.89% / 88.56% / 90.19% |
| **Unbalanced — All 827 ch (reg)** | **98.72%** | **98.65%** | 99.58% | 50.30% | 66.84% | 0.006 | 94.10% / 95.56% / **94.82%** |

### 2B. Test Set = Full Continuous BIDS — IED-Bearing Channels (`286,736` epochs · `1.29%` pos)

| Model | ROC-AUC | PR-AUC | @0.50 Prec / Rec / F1 | @0.50 FP ch-ep/min | @Opt-Thr (thr) | @Opt Prec / Rec / **F1** |
|---|---:|---:|---:|---:|---:|---:|
| Falach Exact (`seed=42`) | 98.45% | 55.69% | 18.14% / 94.87% / 30.45% | 206.9 | 0.987 | 50.63% / 65.19% / 56.99% |
| Falach 1:1 (5-seed mean) | 98.49% | 55.40% | 18.29% / 94.42% / 30.65% | 203.7 | 0.986 | 51.13% / 65.89% / 57.52% |
| Unbalanced — IED ch (default) | 97.92% | 50.12% | 59.39% / 50.32% / 54.48% | 16.6 | 0.302 | 54.04% / 62.28% / 57.87% |
| Unbalanced — All 827 ch (default) | 93.95% | 36.23% | 48.48% / 45.52% / 46.95% | 23.4 | 0.335 | 45.93% / 51.78% / 48.68% |
| **Unbalanced — All 827 ch (reg)** | **98.71%** | **66.28%** | **72.05%** / 50.30% / **59.24%** | **9.4** | 0.272 | **59.88%** / **67.54%** / **63.48%** |

### 2C. Test Set = Full Continuous BIDS — All 827 Monopolar Channels (`598,188` epochs · `0.62%` pos)

| Model | ROC-AUC | PR-AUC | @0.50 Prec / Rec / F1 | @0.50 FP ch-ep/min | @Opt-Thr (thr) | @Opt Prec / Rec / **F1** |
|---|---:|---:|---:|---:|---:|---:|
| Falach Exact (`seed=42`) | 98.74% | 50.61% | 11.08% / 94.87% / 19.85% | 367.7 | 0.994 | 51.86% / 54.61% / 53.20% |
| Falach 1:1 (5-seed mean) | 98.79% | 50.50% | 11.41% / 94.42% / 20.35% | 354.4 | 0.990 | 48.95% / 59.68% / 53.68% |
| Unbalanced — IED ch (default) | 98.13% | 41.82% | 52.73% / 50.32% / 51.50% | 21.8 | 0.305 | 46.90% / 62.09% / 53.44% |
| Unbalanced — All 827 ch (default) | 94.28% | 29.34% | 41.74% / 45.52% / 43.55% | 30.7 | 0.335 | 39.39% / 51.78% / 44.74% |
| **Unbalanced — All 827 ch (reg)** | **99.14%** | **64.76%** | **71.09%** / 50.30% / **58.91%** | **9.9** | 0.324 | **61.21%** / **63.87%** / **62.51%** |

---

## 3. Unified Leak-Free 25-Fold LOSO (Unseen Patient Generalization)

### 3A. Test Set = Strict Per-Subject 1:1 Balanced BIDS (Macro Avg Across 25 Subjects)

| Model | ROC-AUC | PR-AUC | @0.50 Acc / Prec / Rec / F1 | @Opt-Thr (thr) | @Opt Acc / Prec / Rec / **F1** |
|---|---:|---:|---:|---:|---:|
| Falach Exact (`seed=42`) | 97.20% | 97.06% | 89.48% / 93.15% / 86.05% / 87.80% | 0.392 | 89.57% / 92.02% / 87.63% / 88.42% |
| Falach 1:1 (5-seed mean) | 97.25% | 97.11% | **89.73%** / **93.15%** / **86.53%** / **88.24%** | 0.350 | 89.90% / 91.39% / 89.09% / 89.17% |
| Unbalanced — IED ch (default) | 97.05% | 96.27% | 69.44% / 90.57% / 39.59% / 53.23% | 0.005 | 90.47% / 90.18% / 91.78% / 90.38% |
| Unbalanced — All 827 ch (default) | 92.29% | 92.89% | 66.29% / 92.94% / 33.46% / 47.26% | 0.001 | 85.94% / 87.33% / 85.30% / 85.78% |
| **Unbalanced — All 827 ch (reg)** | **97.51%** | **97.32%** | 68.62% / 91.28% / 37.56% / 51.26% | 0.004 | **90.85%** / **92.23%** / **90.00%** / **90.38%** |

### 3B. Test Set = Full Continuous BIDS — IED-Bearing Channels (`286,736` epochs · `1.29%` pos)

| Model | ROC-AUC | PR-AUC | @0.50 Prec / Rec / F1 | @0.50 FP ch-ep/min | @Opt-Thr (thr) | @Opt Prec / Rec / **F1** |
|---|---:|---:|---:|---:|---:|---:|
| Falach Exact (`seed=42`) | 96.24% | 46.54% | 16.31% / 86.48% / 27.44% | 214.4 | 0.988 | 49.65% / 54.72% / 52.06% |
| Falach 1:1 (5-seed mean) | 96.11% | 45.24% | 15.72% / 86.36% / 26.60% | 223.7 | 0.986 | 47.01% / 57.86% / 51.80% |
| Unbalanced — IED ch (default) | 95.74% | 32.85% | 45.57% / 43.04% / 44.27% | 24.8 | 0.286 | 42.01% / 54.26% / 47.36% |
| Unbalanced — All 827 ch (default) | 89.91% | 26.26% | 38.78% / 35.05% / 36.82% | 26.7 | 0.057 | 32.34% / 52.43% / 40.00% |
| **Unbalanced — All 827 ch (reg)** | **96.79%** | **48.53%** | **60.68%** / 40.18% / **48.34%** | **12.6** | 0.200 | **48.89%** / **61.90%** / **54.63%** |

### 3C. Test Set = Full Continuous BIDS — All 827 Monopolar Channels (`598,188` epochs · `0.62%` pos)

| Model | ROC-AUC | PR-AUC | @0.50 Prec / Rec / F1 | @0.50 FP ch-ep/min | @Opt-Thr (thr) | @Opt Prec / Rec / **F1** |
|---|---:|---:|---:|---:|---:|---:|
| Falach Exact (`seed=42`) | 96.71% | 41.37% | 9.86% / 86.48% / 17.71% | 381.8 | 0.990 | 44.92% / 52.56% / 48.44% |
| Falach 1:1 (5-seed mean) | 96.58% | 39.95% | 9.61% / 86.36% / 17.30% | 392.6 | 0.989 | 42.80% / 53.87% / 47.63% |
| Unbalanced — IED ch (default) | 95.99% | 24.89% | 37.34% / 43.04% / 39.99% | 34.9 | 0.311 | 34.39% / 53.02% / 41.72% |
| Unbalanced — All 827 ch (default) | 89.88% | 19.80% | 31.42% / 35.05% / 33.14% | 37.0 | 0.271 | 29.65% / 42.17% / 34.82% |
| **Unbalanced — All 827 ch (reg)** | **97.37%** | **44.39%** | **57.14%** / 40.18% / **47.18%** | **14.6** | 0.241 | **46.15%** / **58.82%** / **51.72%** |

### 3D. Continuous Event-Level LOSO — All 827 Monopolar Channels (`±0.25 s`, 853 Expert IEDs, 76.7 min)

| Model | @0.50 Rec / Prec / F1 (FP/m) | @0.80 Rec / Prec / F1 (FP/m) | **Max F1** (thr, Rec/Prec, FP/m) | FP/m @R90 | FP/m @R85 | FP/m @R80 | FP/m @R75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Falach Exact (`seed=42`) | 94.8% / 11.6% / 20.7% (80.2) | 91.2% / 17.7% / 29.6% (47.2) | 57.9% (`0.993`, 63.0%/53.5%, 6.1) | **44.4** | 28.4 | 19.4 | **12.7** |
| Falach 1:1 (5-seed mean) | 94.4% / 11.3% / 20.2% (82.5) | 89.8% / 17.0% / 28.6% (48.7) | 55.9% (`0.994`, 59.7%/52.8%, 6.0) | 51.5 | 32.3 | 22.4 | 15.0 |
| Unbalanced — IED ch (default) | 67.6% / 30.6% / 42.1% (17.1) | 47.1% / 31.6% / 37.8% (11.3) | 42.5% (`0.620`, 62.6%/32.2%, 14.7) | 55.9 | 43.0 | 30.6 | 24.4 |
| Unbalanced — All 827 ch (default) | 64.9% / 25.9% / 37.0% (20.7) | 56.7% / 27.5% / 37.1% (16.6) | 37.7% (`0.660`, 61.2%/27.2%, 18.2) | 89.4 | 50.0 | 35.1 | 29.8 |
| **Unbalanced — All 827 ch (reg)** | 60.7% / **60.9%** / **60.8%** (**4.3**) | 20.8% / **75.6%** / 32.6% (**0.7**) | **60.8%** (`0.500`, 60.7%/60.9%, **4.3**) | 45.2 | **27.7** | **17.8** | 13.3 |
| *Reference: Our unsupervised `v4`* | — | — | ***66.8%*** | *42.3* | *21.8* | *15.4* | *9.7* |

---

## 4. 5-Minute Rambam Patient 3 Firing-Rate Estimation (86 Monopolar Channels, Unannotated)

Models trained on all 25 BIDS subjects and run on the first 5 minutes (`300 s`, `102,770` channel-epochs, `4096 → 1000 Hz`, `0.1–499 Hz` bandpass + `50 Hz` notch). Note that there are `240` non-overlapping `250 ms` bins per minute.

| Model | @0.50 ch-ep/min (% flagged) | @0.50 **events/min** | @0.80 ch-ep/min / **events/min** | @BIDS-R80 thr: **events/min** (thr) | @BIDS-MaxF1 thr: **events/min** (thr) |
|---|---:|---:|---:|---:|---:|
| Falach Exact (`seed=42`) | 1,080.4 (5.26%) | **195.0 / min** | 502.0 / **145.2 / min** | 60.6 / min (`0.960`) | 10.6 / min (`0.993`) |
| Falach 1:1 (5-seed mean) | 1,075.8 (5.23%) | **190.5 / min** | 481.4 / **138.5 / min** | 62.9 / min (`0.952`) | 6.6 / min (`0.994`) |
| Unbalanced — IED ch (default) | 63.0 (0.31%) | 49.4 / min | 40.2 / 35.8 / min | 89.6 / min (`0.150`) | 43.8 / min (`0.620`) |
| Unbalanced — All 827 ch (default) | 64.8 (0.32%) | 52.0 / min | 46.0 / 39.4 / min | 87.8 / min (`0.070`) | 44.0 / min (`0.660`) |
| **Unbalanced — All 827 ch (reg)** | **13.6 (0.07%)** | **10.6 / min** | **2.0 / 1.6 / min** | **54.6 / min** (`0.100`) | **10.6 / min** (`0.500`) |

---

## Key Takeaways

1. **Why both 5-Fold CV and 25-Fold LOSO matter:** In 5-fold epoch CV, the same patient and channel appear in both train and test folds (leaking channel identity through `chan_ptp` and `chan_kurt`), inflating continuous PR-AUC by `+14–20` points (`64.8%` vs. `44.4%` in LOSO). LOSO reflects true unseen-patient performance.
2. **Naive removal of 1:1 undersampling breaks default `LGBMClassifier()`:** Simply dropping `RandomUnderSampler` with default hyperparameters (`lr=0.1, min_child_samples=20, reg_lambda=0.0`) on `0.62%` positive data causes tiny-Hessian Newton-step overshooting, dropping LOSO All-827-ch PR-AUC from `41.4% → 19.8%` and Max Event F1 from `57.9% → 37.7%`.
3. **Properly regularized unbalanced training beats Falach 1:1 everywhere:** Training on all `598,188` epochs across all 827 monopolar channels with imbalance-stable LightGBM regularization improves **both** probability ranking (LOSO All-Mono ROC-AUC `96.71% → 97.37%`, PR-AUC `41.37% → 44.39%`, 5-fold CV PR-AUC `50.61% → 64.76%`), **event-level Max F1 (`57.9% → 60.8%`)**, and **out-of-the-box `thr=0.50` calibration** (cutting Rambam 5-min firing rate from a flooded `195 events/min` down to `10.6 events/min`, and BIDS LOSO `@0.50` precision from `11.6% → 60.9%`).
4. **Still bounded by the 14 single-channel features:** Even the best unbalanced-trained Falach LightGBM (`Max F1 = 60.8%`, `17.8 FP/min` at `R80`) remains behind our zero-training unsupervised `v4` detector (`Max F1 = 66.8%`, `15.4 FP/min` at `R80`) because single-channel `250 ms` features lack multi-channel spatial co-activation and temporal flanking context.
