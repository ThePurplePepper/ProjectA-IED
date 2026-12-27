# IED Detection in Human sEEG — Implementation Guide for Model Development and Comparison

## 1. General Code Structure and Implementations

Keep one shared training and data pipeline so that architecture changes are isolated from preprocessing and evaluation. The exact folder layout is flexible; the important interfaces are:

* **`IEDDataModule` (`LightningDataModule`)**: patient-level splits, loading/windowing, preprocessing, reference selection, masks and metadata.
* **`BaseIEDModel` (`LightningModule`)**: common training/validation/test steps, losses, metrics, optimizers, W&B logging and checkpoint logic.
* **Model folders**: each neural architecture inherits from `BaseIEDModel` and contains its implementation plus a mostly static architecture config. The feature-based baseline (Model 5 / Falach LightGBM) may live outside Lightning, but must use the same DataModule splits and evaluation code.
* **Training script + training config**: `train.py` and its config select the model, dataset, reference scheme, preprocessing preset, seed and training hyperparameters. The chosen model loads its own architecture config.

```text
IEDDataModule  →  selected BaseIEDModel subclass  →  shared Lightning Trainer
```

When building this, ensure:
* Absolutely no data leakage.
* A random seed in the config makes a fully reproducible run.
* Efficient data retrieval that will support a large dataset.
* Possibility for adding augmentations.
* Track trainings inside Weights & Biases (`https://wandb.ai/site/`) and log the complete config and everything needed to recreate and tune the results later.

---

## 2. Model Family to Implement

Implement these incrementally. Each model is built to answer one question, and each step changes one thing relative to an earlier model, so that differences in performance can be attributed. All neural models take the same multichannel windows, masks and patient splits.

The descriptions below fix the idea being tested, not the exact architecture: layer counts, kernel sizes, pooling and fusion details are flexible. Keep comparisons fair (similar parameter budget and the same training recipe where possible) and record design choices in W&B.

1. **Per-contact temporal CNN — morphology baseline**
   * *Question:* How much can be detected from the waveform shape of single contacts alone, with no spatial context?
   * *Idea:* A shared temporal encoder (1D CNN) turns each contact into an embedding independently; contact embeddings are combined with a fixed pooling (e.g. mean/max) and a small classifier head. Capturing several time scales (parallel kernels, dilations, etc.) is a good idea, but the exact design is flexible.
2. **+ Local spatial integration along the shaft — main model**
   * *Question:* Does the local spread of a discharge across neighbouring contacts on the same shaft improve detection?
   * *Idea:* Keep the Model 1 encoder, but respect contact order within each electrode shaft and let neighbouring contacts share information before pooling (e.g. a convolution across adjacent contacts, or any other local operator). Keep everything else as in Model 1 so the difference isolates spatial context.
3. **Learned contact weighting**
   * *Question:* Can the model learn which contacts to trust, instead of treating all contacts equally?
   * *Idea:* Replace the fixed pooling with a lightweight learned weighting over contacts (gating or attention pooling — no need for a full Transformer). Besides performance, check whether the learned weights concentrate on the contacts where IEDs were annotated.
4. **Waveform + frequency — dual domain**
   * *Question:* Does an explicit time-frequency view add information that the waveform encoder does not already learn by itself?
   * *Idea:* Add a second branch on a time-frequency representation (STFT, wavelets, band power, …) and fuse it with the waveform embedding. Make the branch switchable so raw-only and raw+frequency runs differ only in that branch.
5. **Temporal context + global channel attention (U-IEDNet-inspired) — high-capacity comparator**
   * *Question:* Do longer-range temporal modelling and interactions across all contacts (not only neighbours), at higher capacity, beat the simpler controlled models — and is the gain worth the cost?
   * *Idea:* Loosely follow U-IEDNet: a per-contact temporal encoder with a sequence block (e.g. a recurrent layer), followed by a small attention module across contacts. A segmentation decoder is optional and only makes sense if precise event-interval labels exist. This is the only Transformer-style model in the initial comparison.

---

## 3. NMF as a Reference and Dimensionality-Reduction Tool

NMF / convolutive NMF is not one of the model architectures. Treat it as a shared tool that sits next to the models:

* **Data reference:** fit (convolutive) NMF on the training set only to extract recurring spatiotemporal components. Use them to explore the data, sanity-check annotations and see which IED patterns and artefacts are present.
* **Dimensionality reduction:** expose NMF activations (or a low-rank reconstruction) as a preprocessing preset in the DataModule, so any model can be run on the reduced representation and compared with raw input.
* **Interpretability reference:** compare what the models learn (embeddings, Model 3 contact weights) with the NMF components — do the networks pick up the same spatial patterns?

Fit the factorisation on training data only and log the fitted factors with the run, so the reduction itself cannot leak test information.

---

## 4. Recommended Implementation Order

1. **Infrastructure + reproducibility:** DataModule, patient-level split manifest, preprocessing presets, W&B, event-level metrics and shared Lightning base class.
2. **Models 1–4:** test out the different models and implement them, compare with hypotheses.
3. **NMF tool:** component extraction for data exploration, and a low-rank input preset — does that change the models significantly?
4. **Model 5:** the U-IEDNet-inspired comparator, only after the simpler models and the evaluation pipeline are stable since it requires longer training.

---

## 5. Configuration Philosophy

Architecture configs should remain mostly static inside each model folder. The training config next to `train.py` should select the experimental choices rather than duplicate architecture details.

| Training config selects | Model config contains |
|---|---|
| `model name` | kernel sizes/dilations, hidden dimensions, number of blocks |
| dataset + patient split | spatial fusion type and internal layer sizes |
| reference: bipolar / referential / both | frequency-branch definition if applicable |
| preprocessing preset (incl. NMF reduction) + window length | U-IEDNet-inspired block settings |
| seed + optimizer + LR + batch size | other architecture-specific constants |

---

## 6. Evaluation Rule

All models must use exactly the same patient-level train/validation/test splits and the same event-matching/post-processing rules. Report window-level diagnostics if useful, but model selection should focus on event-level sensitivity/precision and false positives per hour on continuous recordings. Thresholds are chosen on validation data only; the test set is evaluated once the model and threshold are fixed. Report every model against both Model 1 and the baseline already made.

---

## 7. Starting References

* **Falach et al. (2024)**, *Scientific Data* — public intracranial IED dataset and feature-based LightGBM baseline.
* **Sun et al. (2025)**, *Epilepsia* — U-IEDNet: convolution + BiGRU temporal encoding, Transformer-based interchannel fusion and optional temporal segmentation decoder.
* **Geng et al. (2021)**, *Journal of Neural Engineering* — deep learning and augmentation approaches for intracranial IED detection.
* **Unsupervised/convolutive NMF** for intracranial IED detection — background for the NMF reference and dimensionality-reduction tool.
