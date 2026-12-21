# Model training foundation

Shared Lightning/W&B framework for trained IED models (Milestone 1). It provides data handling,
a base model and a training entry point; no production architecture is included yet.

| Path | Purpose |
|---|---|
| `src/ied_detector/training/data.py` | `IEDDataModule`, window labeling, patient-level splits |
| `src/ied_detector/training/base_model.py` | `BaseIEDModel`, model registry, `TinyTestModel` (tests only) |
| `scripts/train.py` | Loads `configs/train.yaml`, seeds, builds DataModule/Trainer, logs to W&B |
| `configs/train.yaml` | Experiment, data, optimizer, trainer, checkpoint and W&B settings |

## Running

```sh
uv run python scripts/train.py                                   # defaults from configs/train.yaml
uv run python scripts/train.py -o trainer.max_epochs=5 -o wandb.mode=disabled -o data.reference=bipolar
uv run python -m unittest tests.test_training_foundation         # foundation tests (CPU, ~30 s)
```

`-o key.sub=value` overrides any config value (parsed as YAML). Each run writes to
`outputs/runs/<run_name>/`: `checkpoints/` (best by `val/auprc` and `last.ckpt`), `csv/metrics.csv`,
`run_metadata.json` and, unless W&B is disabled, `wandb/`.

## Data and labels

- **Patient split.** On the first run a seeded train/val/test split by patient is saved to
  `data.split_path` (under the ignored `outputs/`) and reused afterwards. Loading fails if the
  partitions overlap, a recording now resolves to a different patient, a new patient appears, or the
  split seed/fractions differ from the config; use a new `split_path` to create a different split.
- **Windows.** `window_sec`/`stride_sec` windows over each recording. Batches contain `x`
  `(batch, channels, samples)` zero-padded to the largest channel count, `channel_mask`, `y`,
  `label_mask`, and metadata (`recording_key`, `subject_id`, `start_sec`, `start_sample`, `sfreq`,
  `channel_names`) to map predictions back to the source. `dataset.window_table()` lists the same per item.
- **Labeling rule.** Positive if an expert mark lies at least `label_edge_sec` inside the window;
  unknown if a mark is within `label_tolerance_sec` of the window but not inside it centrally; negative
  only inside reviewed time with no nearby mark. Unknown windows are dropped by default or kept with
  `label_mask=False` (`include_unknown: true`).
- **Annotation coverage.** Falach et al. (2024) annotated the whole exported 1–5 min segment, so
  `review_coverage: full_recording` treats each recording as reviewed. Channel coverage differs
  between centres (full montage for 10 UCLA patients, mostly medial MTL contacts otherwise), so labels
  are window-level only. Some recordings have marks only in part of the file (e.g. sub-16, sub-17,
  sub-24); set `review_coverage: none` if that coverage is in doubt.
- **Preprocessing.** Resampling to `sfreq`, line-noise notch, band-pass, `reference`
  (`as_recorded` = scalp reference used by the annotators, or `bipolar`) and `normalize`
  (`recording` per-channel robust z-score, `train` global statistics fitted on training patients only
  and stored in checkpoints, or `none`).
- **Augmentation.** Pass `train_transform=` to `IEDDataModule`; it is applied to training items only.
- **Memory.** Recordings are loaded and preprocessed fully in memory (the EDF loader preloads). The
  25 Falach recordings fit comfortably (~0.7 GB float32); measure before using larger datasets.

## Adding a model

```python
from ied_detector.training import BaseIEDModel, register_model

@register_model("temporal_cnn")
class TemporalCNN(BaseIEDModel):
    def __init__(self, n_filters: int = 32, **base_kwargs):
        super().__init__(**base_kwargs)  # window_samples, sfreq, lr, weight_decay, pos_weight
        ...

    def forward(self, x, channel_mask):  # -> one logit per window, shape (batch,)
        ...
```

Import the module in `ied_detector/training/__init__.py` so it registers, set `model.name`, and put
architecture settings in `configs/models/<name>.yaml` (loaded automatically; `model.*` overrides it).
The base class provides masked BCE loss, AdamW, and `val/`/`test/` AUROC, AUPRC and F1 at 0.5.
These are window-level metrics; event-level evaluation is deferred.

## W&B tracking

`wandb.mode` is `offline` by default (no account needed; sync later with `wandb sync`), `online`
for shared runs, or `disabled`. Runs record the shareable config, seed, split and data versions,
Git commit/dirty flag, library versions, metrics and checkpoint details. Data paths are reduced to
names, patient identifiers are not logged, and checkpoints are not uploaded (`log_model: false`).
Confirm what the W&B project permits before uploading recordings, identifiers, predictions or
checkpoints. Log in with `wandb login` or `WANDB_API_KEY`; never put credentials in configs.

## Reproducibility

`seed` and `trainer.deterministic: true` give repeatable CPU runs in the same environment (tested).
Exact reproducibility across hardware and library versions is not guaranteed. The split has its own
`data.split_seed`, so model seeds can vary without changing patient assignments. The test partition
is not evaluated unless `run_test: true`.
