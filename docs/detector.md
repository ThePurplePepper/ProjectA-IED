# Multi-Sign & Spatially-Local Multi-Channel IED Candidate Detector (`v4`)

> Implementation: [`src/ied_detector/detector.py`](../src/ied_detector/detector.py) · Displayer wrapper: [`src/ied_detector/displayer.py`](../src/ied_detector/displayer.py) · Benchmark script: [`scripts/eval_detector_bids.py`](../scripts/eval_detector_bids.py)

## 1. Purpose & Design Principles

This detector is a **Stage-1 candidate IED proposer** that powers the interactive Streamlit annotation GUI ([`app/annotator_gui.py`](../app/annotator_gui.py)). Its design is governed by four requirements:

1. **High recall (low false-negative rate):** As a base filter feeding human clinical review, it prioritizes surfacing true IEDs even when accepting false positives, while exposing calibrated thresholds for stricter workflows.
2. **Unsupervised (zero ML training):** Because the GUI is used to label the clinical Rambam dataset from scratch, avoiding a BIDS-trained classifier in Stage 1 prevents domain-shift overfitting (NREM sleep / Blackrock 2 kHz → clinical Rambam 4096 Hz) and avoids confirmation bias in the ground-truth reference dataset.
3. **Spatially-local multi-channel sEEG heuristic:** True IEDs are focal to a local brain area and typically propagate across nearby contacts (80.8% of expert-annotated BIDS events span $\ge 2$ channels; 62.4% span $\ge 3$). The detector weights cross-channel support using a **3D MNI distance kernel** (when electrode coordinates exist) or a **same-shaft contact-spacing kernel** (fallback for clinical recordings like Rambam `Patient3`), and highlights only focal participating channels with **3-tier intensity color-coding**.
4. **Chunked streaming speed:** Runs in 30 s chunks (aligned with Rambam parquet row groups) with internal anti-aliased decimation to ~250–256 Hz, allowing 1+ hour 4096 Hz recordings (~2.3 GB on disk) to stream incrementally at ~2.3 s per 30 s chunk and ~125 MB RAM.

---

## 2. Literature Grounding

| Method / Feature | Paper Source | Role in Detector |
|---|---|---|
| Multi-scale spike wavelet matching | Quon et al., *Clin. Neurophysiol.* (2022) — AiED (generalizing 60 ms triangle across 35–140 ms) | Catches both classic spikes (20–70 ms) and broader sharp waves / atypical Type 3 IEDs (70–200 ms) |
| Subband Teager–Kaiser Energy Operator (TKEO) & Amplitude/Slope | Falach et al., *Scientific Data* (2024) — top SHAP features (`ptp_amp`, `kaiser 1–2`) & Geva-Sagiv/Staresina baseline | Joint amplitude × sharpness response immune to slow high-amplitude waves |
| 10–60 Hz & 4–45 Hz log-envelope Z-scoring | Janca et al. (2015, cited in Quon et al. 2022) | Strips $<4\text{ Hz}$ NREM slow waves and Gaussianizes right-skewed envelope tails |
| Broadband spectral entropy & flanking isolation / anti-spindle | Falach et al. (2024) `#2` SHAP (`entropy`) & Quon et al. (2022) Grad-CAM | Separates brief broadband spikes from narrowband sleep spindles (11–16 Hz) and sustained bursts |
| Spatially-local multi-channel co-activation & propagation | Antoniades et al., *IEEE TNSRE* (2017) | Rewards nearby contacts along a shaft / 3D neighborhood and suppresses distant unrelated cross-probe coincidences |

---

## 3. Signal Conditioning Pipeline

For every scanned chunk $[t_{\min}, t_{\max})$ (padded by `margin_sec = 2.0 s` on each side):

1. **Montage separation:** In Monopolar mode (`bipolar=False`), strictly keeps monopolar contacts (preventing pre-computed bipolar channels in mixed BIDS EDFs from double-counting a single-contact spike). In Bipolar mode (`bipolar=True`), uses pre-computed bipolar channels if present, else computes adjacent-contact pairs per shaft (`to_bipolar`).
2. **Anti-aliased decimation:** When $f_s > 1.25 \cdot f_{\text{target}}$, applies a zero-phase 4th-order Butterworth low-pass at $0.40 f_{\text{out}}$ and decimates by integer factor $q = \text{round}(f_s / 256)$ (exact $16\times$ for $4096 \to 256\text{ Hz}$; exact $8\times$ for $2000 \to 250\text{ Hz}$).
3. **Notch & Bandpass filtering:** Zero-phase IIR notch at `line_freq` (50 Hz default or BIDS `PowerLineFrequency`) and harmonics, followed by a 4th-order zero-phase Butterworth bandpass (`1–70 Hz`).
4. **Bad / dead channel guard:** Computes per-channel robust scale (`1 s` block median MAD) and excludes flat channels ($\text{MAD} \le 10^{-6}$) or extreme-variance artifact channels ($\text{MAD} > 8 \times \text{median}(\text{MAD})$).
5. **Robust 1-second block normalization:** Following Quon et al. (2022), every sign's background center $\mu_c$ and scale $\sigma_c$ are computed as the median of medians and median of MADs ($\times 1.4826$) across non-overlapping 1 s blocks. This makes baselines immune to both frequent large spikes and brief flat spots.

---

## 4. The Five Signs

Each sign maps a signal feature to $[0, 1]$ via a logistic sigmoid $\sigma(x) = (1 + e^{-x})^{-1}$:

### Sign 1 — Multi-Scale Wavelet & 4–45 Hz Spike Band (`wavelet` / `WAV`)
- Convolves each channel with 3 zero-mean $L_2$-normalized Ricker (Mexican-hat) wavelets at widths **35 ms**, **75 ms**, and **140 ms**.
- Normalizes the **signed** response before taking $|\cdot|$ to obtain a true zero-mean Z-score, takes the max across scales, and maps via $\sigma(0.55 (z_{\text{wav}} - 5.5))$.
- Blends (`0.55` / `0.45`) with a log-scaled **4–45 Hz** spike-band local-max envelope Z-score $\sigma(0.95 (z_{\text{log-mid}} - 2.2))$ that removes $<4\text{ Hz}$ NREM slow waves and $>45\text{ Hz}$ muscle noise.

### Sign 2 — Subband 15–60 Hz Log-TKEO Energy (`tkeo` / `TKEO`)
- Bandpass filters into **15–60 Hz** (matching Paper 1's top-ranked DWT detail subbands `kaiser 1–2`), computes the discrete Teager–Kaiser Energy Operator $\psi[n] = |x[n]^2 - x[n-1]x[n+1]|$, smooths over 35 ms, takes $\log(\sqrt{\bar{\psi}} + \epsilon)$, robust-normalizes, and maps via $\sigma(0.85 (z_{\text{tkeo}} - 2.3))$.

### Sign 3 — Peak-to-Peak Amplitude & Slope Surge (`amp_slope` / `AMP`)
- Computes 120 ms sliding peak-to-peak amplitude $z_{\text{ptp}}$ and 40 ms sliding max first-derivative $|x[n]-x[n-1]|$ $z_{\text{slope}}$.
- Combines via geometric mean $z_{\text{as}} = \sqrt{\max(z_{\text{ptp}}, 0)\,\max(z_{\text{slope}}, 0)}$ (requiring **both** large amplitude **and** steep gradient) and maps via $\sigma(0.55 (z_{\text{as}} - 5.0))$.

### Sign 4 — Janca 10–60 Hz Log-Envelope (`broadband` / `LOGHF`)
- Computes the Hilbert analytic envelope of the **10–60 Hz** band, takes $\log(\text{env} + \epsilon)$ to Gaussianize the right-skewed background, robust-normalizes, and maps via $\sigma(1.15 (z_{\text{bb}} - 2.3))$.

### Sign 5 — Transient / Anti-Spindle & Spectral Entropy (`transient` / `TRNS`)
Evaluated on each extracted candidate peak window ($\pm 125\text{ ms}$ / $\pm 250\text{ ms}$) to separate brief broadband IEDs from rhythmic sleep spindles and sustained noise bursts:
- **Flanking isolation (`0.32`):** ratio of 100 ms core envelope to 800 ms flanking envelope in 10–60 Hz (blended between primary and locally-weighted best neighbor), mapped via $\sigma(1.5 (\text{iso} - 1.85))$.
- **Low oscillation count (`0.28`):** number of half-amplitude peaks $n_{\text{osc}}$ in $|x_{10\text{–}60\text{ Hz}}|$ over $\pm 250\text{ ms}$, mapped via $\sigma(0.75 (4.5 - n_{\text{osc}}))$ (spikes have 1–3 peaks; sleep spindles have 5–9+).
- **10–60 Hz kurtosis (`0.22`):** excess kurtosis over 250 ms, mapped via $\sigma(0.85 \cdot \text{kurt})$.
- **Broadband spectral entropy (`0.18`):** normalized Shannon entropy of the 250 ms Hann-windowed PSD, mapped via $\sigma(9.0 (H_{\text{spec}} - 0.36))$ (impulses spread power broadly across frequencies; slow waves and spindles concentrate power in a narrow peak).

---

## 5. Spatial Locality Kernel & Confidence Rating Formula (`v4`)

### 5.1 Pairwise Spatial Locality Matrix $W_{ij}$
Cached once per recording (`_build_locality_matrix_cached`, with $W_{ii} = 0$):
- **3D MNI152 coordinates available** (18/25 BIDS subjects via `*_electrodes.tsv`):
  $$W_{ij} = \exp\!\left(-\frac{d_{ij}^2}{2\sigma_{\text{mm}}^2}\right), \quad \sigma_{\text{mm}} = 22\text{ mm}$$
  Adjacent contacts (~4 mm) get $W \approx 0.98$, nearby ipsilateral structures (~15–20 mm) get $0.66\text{–}0.79$, and contralateral probes (~65 mm) get $W \approx 0.01$.
- **Fallback when 3D coordinates are absent** (Rambam `Patient3`, BIDS `sub-08` & `sub-10..15`):
  - **Same shaft:** $W_{ij} = \exp\!\left(-\frac{|\Delta\text{contact}|^2}{2\sigma_c^2}\right)$ with $\sigma_c = 4.0$ ($\Delta=1 \to 0.97$, $\Delta=2 \to 0.88$, $\Delta=4 \to 0.61$, $\Delta=8 \to 0.14$).
  - **Different shafts:** `0.35` if anatomical prefixes match hemisphere (`L*`/`R*`), `0.08` if opposite hemispheres, or `0.15` for generic shaft names (`P1..P7`).

### 5.2 Per-Peak Scoring & Focal Channel Highlighting
1. **Permissive peak proposal:** Combine the 4 continuous energy maps per channel using a soft-OR + mean blend:
   $$C(c, t) = 0.45 \left(1 - \prod_{k \in S_E} (1 - w_k s_k(c, t))\right) + 0.55 \left(\frac{1}{|S_E|} \sum_{k \in S_E} s_k(c, t)\right)$$
   Find local peaks of $\max_c C(c, t)$ above `floor_score = 0.20`, separated by at least `merge_window_sec = 0.20 s`.

2. **Spatially-local neighbor weighting:** Around each peak $t_p \pm 70\text{ ms}$, let $b = \arg\max_c C_c$ be the primary channel ($s_1 = C_b$). Compute locally weighted neighbor scores $L_j = W_{bj} C_j$:
   - $b_2 = \arg\max_{j \neq b} L_j$, $s_{2,\text{loc}} = L_{b_2}$, and $s_{\text{top2}}$ (mean of top-2 local neighbor scores).
   - $s_{\text{shaft}} = \max_{j \neq b,\, \text{shaft}(j)=\text{shaft}(b)} L_j$.
   - Each continuous sign blends primary + locally-weighted best neighbor: $0.65\,s_k(b) + 0.35\,W_{b,b_2} s_k(b_2)$.
   - **Isolated-contact guard:** If a recording has a lone electrode with no neighbor in the kernel ($\max_j W_{bj} < 0.25$, e.g. `RA3` in `sub-04`), it is not artificially crushed by a missing neighbor.

3. **Background-relative & locality-aware focal channel list (`channels` + `channel_scores`):**
   On large arrays ($N_{\text{valid}} \ge 16$), the 140 ms soft-OR background floor sits around $m_{\text{bg}} = \min(\text{median}_c C_c,\, 0.55) \approx 0.33\text{–}0.43$. A channel $j$ joins `channels` if:
   - **Local** ($W_{bj} \ge 0.30$) and $C_j \ge \max(0.44,\, 0.50\,s_1,\, m_{\text{bg}} + 0.12)$ (or $\max(0.36,\, 0.42\,s_1)$ on small arrays $< 16\text{ ch}$), **or**
   - **Distant** ($W_{bj} < 0.30$) and independently very strong: $C_j \ge \max(0.60,\, 0.78\,s_1,\, m_{\text{bg}} + 0.22)$.
   - Each participating channel's score $C_j$ is saved in `channel_scores` so the GUI renders **3-tier intensity color-coding** relative to $s_1$: **Primary** ($\ge 0.85\,s_1$, deep crimson, thick), **Strong** ($0.68\text{–}0.85\,s_1$, orange), and **Mild** ($< 0.68\,s_1$, amber).

4. **Multi-channel energy consensus & $N$-channel extreme-value adjustment:**
   $$E_{\text{mc}} = 0.65\,E_{\text{signs}} + 0.35\,(0.55\,s_1 + 0.30\,s_{2,\text{loc}} + 0.15\,s_{\text{shaft}})$$
   $$E = \operatorname{clip}\!\left(E_{\text{mc}} - k_N \ln\max\!\left(\frac{N_{\text{valid}}}{12},\, 1\right),\; 0.01,\; 1.0\right), \quad k_N = 0.08$$

5. **Geometric–arithmetic Energy $\times$ Transient fusion:**
   $$F = 0.55\sqrt{E \cdot T} + 0.45\,(0.60\,E + 0.40\,T)$$

6. **Smooth spatial-locality multiplier & artifact guard (`channel_count_factor`):**
   Replaces the brittle `n_channels == 1` cliff with a continuous sigmoid over $s_{2,\text{loc}}$:
   $$M_{\text{loc}} = 0.55 + 0.39\,\sigma\!\big(12(s_{2,\text{loc}} - 0.28)\big) + 0.06\,\operatorname{clip}\!\left(\frac{s_{\text{top2}} - 0.25}{0.35},\, 0,\, 1\right)$$
   - On large arrays ($N_{\text{valid}} \ge 20$), if local support is weak ($s_{2,\text{loc}} < 0.35$), multiply by `0.72` (suppressing isolated or distant-probe coincidences).
   - **Global artifact guard:** Evaluated *before* background pruning; if $N_{\text{valid}} \ge 40$ and $\ge 92\%$ of channels exceed `0.50`, multiply by `0.50`.

7. **Calibrated confidence score:**
   $$\text{confidence} = \sigma\!\big(5.6 \cdot (F \cdot M_{\text{spatial}} - 0.45)\big) \in [0, 1]$$

---

## 6. Parameter Reference (`DetectorConfig`)

| Parameter | Default | Description |
|---|---:|---|
| `chunk_sec` / `margin_sec` | `30.0` / `2.0` | Chunk duration & edge filter warm-up padding (s) |
| `target_sfreq` | `256.0` | Target internal sampling rate (Hz) via integer decimation |
| `bandpass_low` / `bandpass_high` | `1.0` / `70.0` | Main conditioning bandpass edges (Hz) |
| `spike_band_low` / `spike_band_high` | `4.0` / `45.0` | Log spike-band envelope edges for Sign 1 (Hz) |
| `tkeo_band_low` / `tkeo_band_high` | `15.0` / `60.0` | Subband TKEO edges for Sign 2 (Hz) |
| `broadband_low` / `broadband_high` | `10.0` / `60.0` | Janca log-envelope & anti-spindle band edges for Signs 4 & 5 (Hz) |
| `line_freq` | `None` | Power-line notch frequency (auto-reads BIDS metadata, else `50.0 Hz`) |
| `bipolar` | `False` | `False` = monopolar contacts only; `True` = bipolar derivations only |
| `bad_channel_mad_ratio` | `8.0` | Excludes channels whose MAD exceeds $8\times$ the array median MAD |
| `wavelet_widths_sec` | `(0.035, 0.075, 0.140)` | Ricker wavelet widths (s) covering spikes and sharp waves |
| `z0_wavelet` / `sigmoid_slope` | `5.5` / `0.55` | Logistic center & slope for signed Ricker wavelet Z-score |
| `z0_spike_log` / `spike_log_slope` | `2.2` / `0.95` | Logistic center & slope for 4–45 Hz log-envelope Z-score |
| `z0_tkeo_log` / `tkeo_log_slope` | `2.3` / `0.85` | Logistic center & slope for 15–60 Hz subband log-TKEO Z-score |
| `z0_amp_slope` | `5.0` | Logistic center for geometric amplitude × slope Z-score |
| `z0_broadband` / `broadband_sigmoid_slope` | `2.3` / `1.15` | Logistic center & slope for Janca 10–60 Hz log-envelope Z-score |
| `floor_score` / `coincidence_sec` / `merge_window_sec` | `0.20` / `0.07` / `0.20` | Peak extraction floor, $\pm 70\text{ ms}$ co-activation window, and min peak spacing |
| `use_spatial_locality` | `True` | Enables 3D MNI / same-shaft contact-spacing locality matrix $W_{ij}$ |
| `locality_sigma_mm` / `locality_sigma_contacts` | `22.0` / `4.0` | Gaussian spatial kernel widths (3D MNI mm and contact spacing fallback) |
| `locality_same_hemi_diff_shaft` / `locality_diff_hemi_weight` / `locality_unknown_diff_shaft` | `0.35` / `0.08` / `0.15` | Cross-shaft fallback priors when 3D coordinates are absent |
| `local_member_weight` | `0.30` | Minimum $W_{bj}$ to classify a channel as locally connected to the primary peak |
| `coactive_score` / `coactive_large_score` | `0.36` / `0.44` | Minimum local co-activation floor (small $< 16\text{ ch}$ vs large $\ge 16\text{ ch}$ arrays) |
| `coactive_rel_frac` / `coactive_large_rel_frac` / `coactive_bg_margin` | `0.42` / `0.50` / `0.12` | Relative-to-$s_1$ and above-median background margins for focal channel display |
| `distant_member_score` / `distant_member_rel_frac` / `distant_member_bg_margin` | `0.60` / `0.78` / `0.22` | Stricter prominence criteria for distant ($W_{bj} < 0.30$) contacts to join `channels` |
| `use_multichannel_factor` / `min_channels` | `True` / `1` | Smooth spatial-locality multiplier and optional hard channel-count filter; the GUI uses `min_channels = 1` |
| `single_channel_factor` | `0.55` | Lower asymptote of smooth spatial-locality multiplier for unsupported 1-ch peaks |
| `n_channel_ref` / `n_channel_penalty_k` | `12` / `0.08` | Reference channel count and slope for $N$-channel extreme-value adjustment |
| `same_shaft_min_array` / `cross_shaft_only_factor` | `20` / `0.72` | Large-array penalty when local support $s_{2,\text{loc}} < 0.35$ |
| `global_artifact_min_channels` / `global_artifact_frac` / `global_artifact_penalty` | `40` / `0.92` / `0.50` | Penalty when $\ge 92\%$ of a large ($\ge 40\text{ ch}$) array spikes simultaneously |
| `cal_center` / `cal_slope` | `0.45` / `5.6` | Final logistic calibration onto $[0, 1]$ |
| `active_signs` / `confidence_threshold` | All 5 signs / `0.55` | Subset of signs and minimum calibrated confidence (default GUI preset: `0.60`) |

---

## 7. Benchmark Results — 25-Subject BIDS Dataset & Rambam `Patient3`

Evaluated via `uv run python scripts/eval_detector_bids.py` across **all 25 subjects** (`data/public_bids/ieeg_ieds_bids/`, **76.7 min**, **853 expert-annotated IEDs**; greedy 1-to-1 nearest timestamp matching).

### 7.1 Old (`v3`, Global Multi-Channel) vs. New (`v4`, Spatial Locality) — $\pm 0.25\text{ s}$

| Threshold | GUI Preset | `v3` Recall | `v4` Recall | `v3` Subj Avg | `v4` Subj Avg | `v3` Prec | `v4` Prec | `v3` F1 | `v4` F1 | `v3` FP/min | `v4` FP/min | FP Change |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.50** | — | 93.8% | **93.7%** | 95.5% | **96.7%** | 10.8% | **13.4%** | 0.194 | **0.235** | 86.1 | **67.2** | **−22.0%** |
| **0.55** | **Max Recall** | 92.0% | **91.9%** | 94.3% | **95.3%** | 13.8% | **16.4%** | 0.239 | **0.278** | 64.1 | **52.3** | **−18.4%** |
| **0.60** | **High Recall** | 89.8% | **89.7%** | 93.3% | **93.7%** | 17.4% | **19.9%** | 0.292 | **0.326** | 47.3 | **40.1** | **−15.2%** |
| **0.65** | — | 87.5% | **87.6%** | 90.1% | **91.8%** | 22.1% | **24.5%** | 0.352 | **0.383** | 34.3 | **30.0** | **−12.5%** |
| **0.70** | **Balanced** | 84.9% | **85.1%** | 88.0% | **90.2%** | 28.1% | **30.3%** | 0.423 | **0.447** | 24.1 | **21.8** | **−9.5%** |
| **0.75** | — | 81.1% | 80.2% | 84.9% | **86.3%** | 35.5% | **36.7%** | 0.494 | **0.504** | 16.4 | **15.4** | **−6.1%** |
| **0.80** | **Strict** | 76.0% | 75.6% | 79.4% | **81.1%** | 47.3% | 46.5% | 0.583 | 0.576 | 9.4 | 9.7 | +3.2% |
| **0.85** | **Ultra-Strict** | 68.0% | **68.0%** | 67.0% | **69.7%** | 63.7% | 61.4% | 0.658 | 0.645 | 4.3 | 4.8 | +11.6% |

### 7.2 Full `v4` Per-Threshold Table (Default Smooth Spatial Locality)

#### Strict Match Tolerance ($\pm 0.25\text{ s}$)

| Threshold | GUI Preset | Recall | Mean Subj Recall | TP | FN | FP | Precision | F1 | TP / min | FP / min | TP : FP Ratio | FP : TP Ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.35** | — | 97.0% | 98.1% | 827 | 26 | 9,851 | 7.7% | 0.143 | 10.8 | 128.4 | 0.08 | 11.91 |
| **0.45** | — | 95.2% | 97.3% | 812 | 41 | 6,578 | 11.0% | 0.197 | 10.6 | 85.7 | 0.12 | 8.10 |
| **0.50** | — | 93.7% | 96.7% | 799 | 54 | 5,156 | 13.4% | 0.235 | 10.4 | 67.2 | 0.15 | 6.45 |
| **0.55** | **Max Recall** | **91.9%** | **95.3%** | 784 | 69 | 4,010 | **16.4%** | 0.278 | 10.2 | 52.3 | 0.20 | 5.11 |
| **0.60** | **High Recall** | **89.7%** | **93.7%** | 765 | 88 | 3,073 | **19.9%** | 0.326 | 10.0 | 40.1 | 0.25 | 4.02 |
| **0.65** | — | 87.6% | 91.8% | 747 | 106 | 2,302 | 24.5% | 0.383 | 9.7 | 30.0 | 0.32 | 3.08 |
| **0.70** | **Balanced** | **85.1%** | **90.2%** | 726 | 127 | 1,672 | **30.3%** | 0.447 | 9.5 | 21.8 | 0.43 | 2.30 |
| **0.75** | — | 80.2% | 86.3% | 684 | 169 | 1,179 | 36.7% | 0.504 | 8.9 | 15.4 | 0.58 | 1.72 |
| **0.80** | **Strict** | **75.6%** | **81.1%** | 645 | 208 | 741 | **46.5%** | 0.576 | 8.4 | 9.7 | 0.87 | 1.15 |
| **0.85** | **Ultra-Strict** | **68.0%** | **69.7%** | 580 | 273 | 365 | **61.4%** | **0.645** | 7.6 | **4.8** | **1.59** | **0.63** |

#### Relaxed Match Tolerance ($\pm 0.50\text{ s}$)

| Threshold | GUI Preset | Recall | Mean Subj Recall | TP | FN | FP | Precision | F1 | TP / min | FP / min | TP : FP Ratio | FP : TP Ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.50** | — | 96.5% | 98.4% | 823 | 30 | 5,132 | 13.8% | 0.242 | 10.7 | 66.9 | 0.16 | 6.24 |
| **0.55** | **Max Recall** | **94.3%** | **97.3%** | 804 | 49 | 3,990 | 16.8% | 0.285 | 10.5 | 52.0 | 0.20 | 4.96 |
| **0.60** | **High Recall** | **91.6%** | **95.5%** | 781 | 72 | 3,057 | 20.3% | 0.333 | 10.2 | 39.8 | 0.26 | 3.91 |
| **0.70** | **Balanced** | **86.4%** | **91.6%** | 737 | 116 | 1,661 | 30.7% | 0.453 | 9.6 | 21.7 | 0.44 | 2.25 |
| **0.80** | **Strict** | **77.0%** | **82.8%** | 657 | 196 | 729 | 47.4% | 0.587 | 8.6 | 9.5 | 0.90 | 1.11 |
| **0.85** | **Ultra-Strict** | **69.1%** | **70.8%** | 589 | 264 | 356 | **62.3%** | **0.655** | 7.7 | **4.6** | **1.65** | **0.60** |

### 7.3 Impact on Large Clinical Arrays (Rambam `Patient3`, 86 Contacts, 7 Shafts)

Evaluated on the first 120 s of `data/rambam/Patient3_ieeg_20260716_025051.parquet` (`thr = 0.60`):
- **Highlighted channels per candidate:** median dropped from **38.5 ch** (max 77 ch) in `v3` → **5.0 ch** (max 16 ch) in `v4` (**7.7× cleaner focal display**).
- **Candidate rate at `0.60`:** dropped from **42.0 / min** (`v3`) → **34.5 / min** (`v4`, **−17.9% fewer noisy candidates**).
- **Large BIDS arrays (`sub-16..25`, 52–77 ch):** FP/min at matched 92% recall dropped from **118.8 → 98.0 FP/min (−17.5%)**, and at 85% recall from **78.9 → 72.1 FP/min (−8.6%)**.
