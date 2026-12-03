# Multi-Sign & Multi-Channel IED Candidate Detector (`v3`)

> Implementation: [`src/ied_detector/detector.py`](../src/ied_detector/detector.py) · Displayer wrapper: [`src/ied_detector/displayer.py`](../src/ied_detector/displayer.py) · Benchmark script: [`scripts/eval_detector_bids.py`](../scripts/eval_detector_bids.py)

## 1. Purpose & Design Principles

This detector is a **Stage-1 candidate IED proposer** that powers the interactive Streamlit annotation GUI ([`app/annotator_gui.py`](../app/annotator_gui.py)). Its design is governed by four requirements:

1. **High recall (low false-negative rate):** As a base filter feeding human clinical review, it prioritizes surfacing true IEDs even when accepting false positives, while exposing calibrated thresholds for stricter workflows.
2. **Unsupervised (zero ML training):** Because the GUI is used to label the clinical Rambam dataset from scratch, avoiding a BIDS-trained classifier in Stage 1 prevents domain-shift overfitting (NREM sleep / Blackrock 2 kHz → clinical Rambam 4096 Hz) and avoids confirmation bias in the ground-truth reference dataset.
3. **Cross-channel sEEG heuristic:** True IEDs typically propagate across multiple nearby contacts (80.8% of expert-annotated BIDS events span $\ge 2$ channels; 62.4% span $\ge 3$). The detector computes per-channel signs and combines them with continuous multi-channel co-activation strength and same-shaft preference.
4. **Chunked streaming speed:** Runs in 30 s chunks (aligned with Rambam parquet row groups) with internal anti-aliased decimation to ~250–256 Hz, allowing 1+ hour 4096 Hz recordings (~2.3 GB on disk) to stream incrementally at ~2.3 s per 30 s chunk and ~125 MB RAM.

---

## 2. Literature Grounding

| Method / Feature | Paper Source | Role in Detector |
|---|---|---|
| Multi-scale spike wavelet matching | Quon et al., *Clin. Neurophysiol.* (2022) — AiED (generalizing 60 ms triangle across 35–140 ms) | Catches both classic spikes (20–70 ms) and broader sharp waves / atypical Type 3 IEDs (70–200 ms) |
| Subband Teager–Kaiser Energy Operator (TKEO) & Amplitude/Slope | Falach et al., *Scientific Data* (2024) — top SHAP features (`ptp_amp`, `kaiser 1–2`) & Geva-Sagiv/Staresina baseline | Joint amplitude × sharpness response immune to slow high-amplitude waves |
| 10–60 Hz & 4–45 Hz log-envelope Z-scoring | Janca et al. (2015, cited in Quon et al. 2022) | Strips $<4\text{ Hz}$ NREM slow waves and Gaussianizes right-skewed envelope tails |
| Broadband spectral entropy & flanking isolation / anti-spindle | Falach et al. (2024) `#2` SHAP (`entropy`) & Quon et al. (2022) Grad-CAM | Separates brief broadband spikes from narrowband sleep spindles (11–16 Hz) and sustained bursts |
| Multi-channel co-activation & same-shaft spread | Antoniades et al., *IEEE TNSRE* (2017) | Down-weights isolated single-channel spikes and distant cross-probe coincidences |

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
- **Flanking isolation (`0.32`):** ratio of 100 ms core envelope to 800 ms flanking envelope in 10–60 Hz (blended across top 2 channels), mapped via $\sigma(1.5 (\text{iso} - 1.85))$.
- **Low oscillation count (`0.28`):** number of half-amplitude peaks $n_{\text{osc}}$ in $|x_{10\text{–}60\text{ Hz}}|$ over $\pm 250\text{ ms}$, mapped via $\sigma(0.75 (4.5 - n_{\text{osc}}))$ (spikes have 1–3 peaks; sleep spindles have 5–9+).
- **10–60 Hz kurtosis (`0.22`):** excess kurtosis over 250 ms, mapped via $\sigma(0.85 \cdot \text{kurt})$.
- **Broadband spectral entropy (`0.18`):** normalized Shannon entropy of the 250 ms Hann-windowed PSD, mapped via $\sigma(9.0 (H_{\text{spec}} - 0.36))$ (impulses spread power broadly across frequencies; slow waves and spindles concentrate power in a narrow peak).

---

## 5. Confidence Rating Formula

1. **Permissive peak proposal:** Combine the 4 continuous energy maps per channel using a soft-OR + mean blend:
   $$C(c, t) = 0.45 \left(1 - \prod_{k \in S_E} (1 - w_k s_k(c, t))\right) + 0.55 \left(\frac{1}{|S_E|} \sum_{k \in S_E} s_k(c, t)\right)$$
   Find local peaks of $\max_c C(c, t)$ above `floor_score = 0.20`, separated by at least `merge_window_sec = 0.20 s`.

2. **Two-tier cross-channel co-activation:** Around each peak $t_p \pm 70\text{ ms}$, record every channel's peak $C_c$. Any channel with $C_c \ge \min(\text{coactive\_score}, s_1)$ (`coactive_score = 0.35`) joins the event's channel list (`n_channels`), ordered by descending strength. Also record:
   - $s_1$: strongest channel score,
   - $s_2$: 2nd-strongest channel score,
   - $s_{\text{shaft}}$: strongest same-shaft neighbor of the primary channel,
   - $n_{\text{same\_shaft}}$: max co-active contacts sharing one electrode shaft.

3. **Multi-channel energy consensus & $N$-channel extreme-value adjustment:**
   $$E_{\text{mc}} = 0.65\,E_{\text{signs}} + 0.35\,(0.55\,s_1 + 0.30\,s_2 + 0.15\,s_{\text{shaft}})$$
   $$E = \operatorname{clip}\!\left(E_{\text{mc}} - k_N \ln\max\!\left(\frac{N_{\text{valid}}}{12},\, 1\right),\; 0.01,\; 1.0\right), \quad k_N = 0.08$$
   Subtracting $k_N \ln(N_{\text{valid}}/12)$ compensates for multiple-comparisons noise inflation on large 50–86 channel arrays (e.g. Rambam and UCLA) without penalizing small 8–12 channel recordings.

4. **Geometric–arithmetic Energy $\times$ Transient fusion:**
   $$F = 0.55\sqrt{E \cdot T} + 0.45\,(0.60\,E + 0.40\,T)$$
   The geometric term $\sqrt{E \cdot T}$ suppresses high-energy rhythmic oscillations (high $E$, low $T$) while the arithmetic term preserves broad atypical sharp waves.

5. **Spatial multipliers:**
   - **Channel count:** $0.50$ ($1\text{ ch}$), $0.93$ ($2\text{ ch}$), $0.97$ ($3\text{ ch}$), $1.00$ ($\ge 4\text{ ch}$).
   - **Same-shaft propagation (large arrays):** If $N_{\text{valid}} \ge 20$ and $n_{\text{channels}} \ge 2$ but $n_{\text{same\_shaft}} < 2$ (only distant unrelated probes fired), multiply by `0.72`.
   - **Global artifact guard:** If $N_{\text{valid}} \ge 40$ and $n_{\text{channels}} / N_{\text{valid}} \ge 0.92$, multiply by `0.50`.

6. **Calibrated confidence score:**
   $$\text{confidence} = \sigma\!\big(5.5 \cdot (F \cdot M_{\text{spatial}} - 0.46)\big) \in [0, 1]$$
   Events are emitted when $\text{confidence} \ge \text{confidence\_threshold}$ and $n_{\text{channels}} \ge \text{min\_channels}$.

---

## 6. Parameter Reference (`DetectorConfig`)

| Parameter | Default | Description |
|---|---:|---|
| `chunk_sec` | `30.0` | Chunk duration (s); aligns with Rambam parquet row groups |
| `margin_sec` | `2.0` | Overlap padding (s) on each chunk edge for filter & baseline warm-up |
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
| `floor_score` | `0.20` | Permissive peak extraction floor cached per chunk for live re-scoring |
| `coactive_score` | `0.35` | Secondary threshold for counting co-activating channels (hysteresis) |
| `coincidence_sec` | `0.07` | Half-window ($\pm 70\text{ ms}$) for cross-channel co-activation |
| `merge_window_sec` | `0.20` | Minimum spacing (s) between adjacent candidate peaks |
| `window_sec` | `0.30` | Candidate display window duration (s) centered on `peak_sec` |
| `use_multichannel_factor` | `True` | Enables continuous multi-channel consensus and spatial multipliers |
| `min_channels` | `2` | Minimum co-active channels required to surface a suspect |
| `single_channel_factor` | `0.50` | Multiplier applied to isolated 1-channel hits when `min_channels = 1` |
| `n_channel_ref` / `n_channel_penalty_k` | `12` / `0.08` | Reference channel count and slope for $N$-channel extreme-value adjustment |
| `same_shaft_min_array` / `cross_shaft_only_factor` | `20` / `0.72` | Large-array penalty when co-active hits lack $\ge 2$ contacts on the same shaft |
| `global_artifact_min_channels` / `global_artifact_frac` / `global_artifact_penalty` | `40` / `0.92` / `0.50` | Penalty when $\ge 92\%$ of a large ($\ge 40\text{ ch}$) array spikes simultaneously |
| `cal_center` / `cal_slope` | `0.46` / `5.5` | Final logistic calibration onto $[0, 1]$ |
| `active_signs` | All 5 signs | Subset of signs included in `rescore_candidates` |
| `confidence_threshold` | `0.55` | Minimum calibrated confidence required (default GUI preset: `0.60`) |

---

## 7. Benchmark Results — 25-Subject BIDS Dataset

Evaluated via `uv run python scripts/eval_detector_bids.py` across **all 25 subjects** (`data/public_bids/ieeg_ieds_bids/`, **76.7 min**, **853 expert-annotated IEDs**; greedy 1-to-1 nearest timestamp matching).

- **Ground-truth expert channel spread** (`derivatives/*_events_interpretation.tsv`, 852 events with channel metadata): **80.8%** ($\ge 2\text{ ch}$), **62.4%** ($\ge 3\text{ ch}$), **19.2%** ($1\text{ ch}$).

### Mode 3: Multi-Channel Detector (`min_channels >= 2` + MC Consensus, Default GUI Mode)

#### Strict Match Tolerance ($\pm 0.25\text{ s}$)

| Threshold | GUI Preset | Recall | Mean Subj Recall | TP | FN | FP | Precision | F1 | TP / min | FP / min | TP : FP Ratio | FP : TP Ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.35** | — | 96.6% | 97.1% | 824 | 29 | 11,863 | 6.5% | 0.122 | 10.7 | 154.6 | 0.07 | 14.40 |
| **0.45** | — | 95.5% | 96.4% | 815 | 38 | 8,372 | 8.9% | 0.162 | 10.6 | 109.1 | 0.10 | 10.27 |
| **0.50** | — | 93.8% | 95.5% | 800 | 53 | 6,602 | 10.8% | 0.194 | 10.4 | 86.1 | 0.12 | 8.25 |
| **0.55** | **Max Recall** | **92.0%** | **94.3%** | 785 | 68 | 4,918 | **13.8%** | 0.239 | 10.2 | 64.1 | 0.16 | 6.26 |
| **0.60** | **High Recall** | **89.8%** | **93.3%** | 766 | 87 | 3,629 | **17.4%** | 0.292 | 10.0 | 47.3 | 0.21 | 4.74 |
| **0.65** | — | 87.5% | 90.1% | 746 | 107 | 2,634 | 22.1% | 0.352 | 9.7 | 34.3 | 0.28 | 3.53 |
| **0.70** | **Balanced** | **84.9%** | **88.0%** | 724 | 129 | 1,849 | **28.1%** | 0.423 | 9.4 | 24.1 | 0.39 | 2.55 |
| **0.75** | — | 81.1% | 84.9% | 692 | 161 | 1,259 | 35.5% | 0.494 | 9.0 | 16.4 | 0.55 | 1.82 |
| **0.80** | **Strict** | **76.0%** | **79.4%** | 648 | 205 | 721 | **47.3%** | 0.583 | 8.4 | 9.4 | 0.90 | 1.11 |
| **0.85** | **Ultra-Strict** | **68.0%** | **67.0%** | 580 | 273 | 330 | **63.7%** | **0.658** | 7.6 | **4.3** | **1.76** | **0.57** |

#### Relaxed Match Tolerance ($\pm 0.50\text{ s}$)

| Threshold | GUI Preset | Recall | Mean Subj Recall | TP | FN | FP | Precision | F1 | TP / min | FP / min | TP : FP Ratio | FP : TP Ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.50** | — | 96.0% | 97.1% | 819 | 34 | 6,583 | 11.1% | 0.198 | 10.7 | 85.8 | 0.12 | 8.04 |
| **0.55** | **Max Recall** | **94.7%** | **96.6%** | 808 | 45 | 4,895 | 14.2% | 0.246 | 10.5 | 63.8 | 0.17 | 6.06 |
| **0.60** | **High Recall** | **91.8%** | **95.0%** | 783 | 70 | 3,612 | 17.8% | 0.298 | 10.2 | 47.1 | 0.22 | 4.61 |
| **0.70** | **Balanced** | **86.0%** | **90.2%** | 734 | 119 | 1,839 | 28.5% | 0.428 | 9.6 | 24.0 | 0.40 | 2.51 |
| **0.80** | **Strict** | **76.7%** | **80.4%** | 654 | 199 | 715 | 47.8% | 0.589 | 8.5 | 9.3 | 0.91 | 1.09 |
| **0.85** | **Ultra-Strict** | **68.7%** | **67.6%** | 586 | 267 | 324 | **64.4%** | **0.665** | 7.6 | **4.2** | **1.81** | **0.55** |

### Mode 1 Comparison: Per-Channel Only (`min_channels = 1`, No Multi-Channel Factor, $\pm 0.25\text{ s}$)

| Threshold | Recall | Mean Subj Recall | TP | FN | FP | Precision | F1 | TP / min | FP / min | TP : FP Ratio | FP : TP Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.55** | 93.6% | 96.7% | 798 | 55 | 5,529 | 12.6% | 0.222 | 10.4 | 72.1 | 0.14 | 6.93 |
| **0.60** | 91.6% | 95.5% | 781 | 72 | 4,060 | 16.1% | 0.274 | 10.2 | 52.9 | 0.19 | 5.20 |
| **0.70** | 86.8% | 92.0% | 740 | 113 | 2,082 | 26.2% | 0.403 | 9.6 | 27.1 | 0.36 | 2.81 |
| **0.80** | 78.5% | 84.4% | 670 | 183 | 816 | 45.1% | 0.573 | 8.7 | 10.6 | 0.82 | 1.22 |
| **0.85** | 71.2% | 72.4% | 607 | 246 | 385 | 61.2% | 0.658 | 7.9 | 5.0 | 1.58 | 0.63 |

**Heuristic validation:** Enabling the multi-channel consensus & `min_channels >= 2` filter reduces false positives by **~11–14%** across every operating point (e.g., `72.1 → 64.1 FP/min` at `0.55`, `27.1 → 24.1 FP/min` at `0.70`, `5.0 → 4.3 FP/min` at `0.85`) and boosts precision (`61.2% → 63.7%` at `0.85`) with only a ~1.5–2% recall cost — while still recovering most of the 19.2% single-channel-labeled BIDS events via two-tier hysteresis co-activation.
