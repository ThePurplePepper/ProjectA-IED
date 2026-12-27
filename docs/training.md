# Model training foundation

Shared Lightning/W&B framework for trained IED models: data handling, a base model, a training entry
point, two CNN architectures (Model 1 `temporal_cnn`, Model 2 `spatial_cnn`) and shared event-level
evaluation.

| Path | Purpose |
|---|---|
| `src/ied_detector/training/data.py` | `IEDDataModule`, window labeling, patient-level splits |
| `src/ied_detector/training/base_model.py` | `BaseIEDModel`, model registry, `TinyTestModel` (tests only) |
| `src/ied_detector/training/layout.py` | Within-shaft contact adjacency (`channel_neighbors`) |
| `src/ied_detector/training/models/` | `temporal_cnn` (Model 1) and `spatial_cnn` (Model 2) |
| `src/ied_detector/training/events.py` | Continuous-recording post-processing and event matching |
| `scripts/train.py` | Loads `configs/train.yaml`, seeds, builds DataModule/Trainer, logs to W&B |
| `scripts/evaluate_events.py` | Event-level comparison of trained runs and the rule-based detector |
| `configs/train.yaml` | Experiment, data, optimizer, trainer, checkpoint and W&B settings |
| `configs/models/*.yaml` | Architecture settings per model |

## Running

```sh
uv run python scripts/train.py                                   # defaults from configs/train.yaml
uv run python scripts/train.py -o trainer.max_epochs=5 -o wandb.mode=disabled -o data.reference=bipolar
uv run python scripts/train.py -o model.name=temporal_cnn        # Model 1
uv run python scripts/train.py -o model.name=spatial_cnn         # Model 2 (same split, seed and recipe)
uv run python -m unittest tests.test_training_foundation tests.test_training_models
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
  `label_mask`, `channel_neighbors` (see below) and metadata (`recording_key`, `subject_id`,
  `start_sec`, `start_sample`, `sfreq`, `channel_names`) to map predictions back to the source. `dataset.window_table()` lists the same per item.
  The float64 `start_sec` and `sfreq` metadata stay on CPU when batches move to an accelerator,
  preserving their precision and allowing Apple MPS, which does not support float64 tensors.
- **Labeling rule.** Positive if an expert mark lies at least `label_edge_sec` inside the window;
  unknown if a mark is within `label_tolerance_sec` of the window but not inside it centrally; negative
  only inside reviewed time with no nearby mark. Unknown windows are dropped by default or kept with
  `label_mask=False` (`include_unknown: true`).
- **Annotation coverage.** Falach et al. (2024) annotated the whole exported 1–5 min segment, so
  `review_coverage: full_recording` treats each recording as reviewed. Channel coverage differs
  between centres (full montage for 10 UCLA patients, mostly medial MTL contacts otherwise), so labels
  are window-level only. Some recordings have marks only in part of the file (e.g. sub-16, sub-17,
  sub-24); set `review_coverage: none` if that coverage is in doubt, or override it per patient or
  recording with `review_overrides: {sub-17: [[120, 170]], sub-24: []}` (`[]` = nothing reviewed, so
  all its windows are unknown). Overrides are part of `data_version`. **Resolve this before training
  Models 1 and 2**: marks end early or are very sparse in sub-16 (ends at 80 s), sub-17, sub-20 (ends
  at 60 s), sub-22 and sub-24 (3 marks each). Note that inputs include contacts outside the reviewed
  (mostly medial temporal) channels at some centres, so a negative window means "no reviewed IED".
- **Preprocessing.** Resampling to `sfreq`, line-noise notch, band-pass, `reference`
  (`as_recorded` = scalp reference used by the annotators, or `bipolar`) and `normalize`
  (`recording` per-channel robust z-score, `train` global statistics fitted on training patients only
  and stored in checkpoints, or `none`).
- **Augmentation.** Pass `train_transform=` to `IEDDataModule`; it is applied to training items only.
- **Memory.** Recordings are loaded and preprocessed fully in memory (the EDF loader preloads). The
  25 Falach recordings fit comfortably (~0.7 GB float32); measure before using larger datasets.

## Channel layout (spatial metadata)

`channel_layout(ch_names)` gives each channel its lower/upper neighbour on the same shaft by contact
number, never by list position; `channel_neighbors` `(batch, channels, 2)` holds those indices with
`-1` for none and for padding. Monopolar contacts neighbour present contacts at ±1 (a missing contact
is a gap). Within-shaft bipolar derivations, stored or computed with `reference: bipolar`, neighbour
the derivations sharing one of their contacts (`RA1-RA3` ↔ `RA3-RA4`). Monopolar contacts and bipolar
derivations are separate groups, because Falach files store both. Unknown names, cross-shaft
derivations, duplicates and ambiguous derivations are *unmapped*: they get no neighbours, are logged
and counted in `summary()` (`unmapped_channels: error` fails instead). All Falach channels map.

## Models 1 and 2

| | Model 1 `temporal_cnn` | Model 2 `spatial_cnn` |
|---|---|---|
| Per contact | shared multi-scale 1D CNN (15/50/150 ms stem, 3 strided blocks, avg+max pool) | same encoder |
| Between contacts | none | residual kernel-3 convolution along each shaft (`spatial_layers`) |
| Pooling / head | masked mean over real contacts, MLP -> 1 logit | same |
| Parameters (1 kHz) | 60,753 | 73,233 (+12,480, +20.5 %) |

Only real contacts are encoded and normalisation is per contact (GroupNorm/LayerNorm), so padding
cannot change predictions; Model 1 is invariant to contact order. Labels are window-level: a positive
window does not imply every contact contains an IED. Train both with the same split, preprocessing,
`seed` and optimiser/trainer settings; `run_metadata.json` records parameter counts. Choose models and
thresholds on validation; keep `run_test: false`.

## Event-level evaluation

`scripts/evaluate_events.py` applies the same rules to trained runs and the rule-based detector
(`--detector`): continuous window probabilities -> merged events at the probability-weighted centre;
only reviewed intervals count; one-to-one closest-first matching within `--tolerance` (0.5 s);
sensitivity, precision, F1 and false positives per reviewed hour. On `--partition val` it sweeps
thresholds and selects max F1; `--partition test` requires `--selection <val.json>` and reuses those
thresholds, rules and data version. Results include annotation coverage (reviewed hours, marks inside
reviewed time). The detector was developed and benchmarked on Falach, so these subjects are not an
independent test set for it.

```sh
uv run python scripts/evaluate_events.py --run outputs/runs/<m1> --run outputs/runs/<m2> --detector \
    --partition val --output outputs/event_eval/val.json
uv run python scripts/evaluate_events.py --run outputs/runs/<m1> --run outputs/runs/<m2> --detector \
    --partition test --selection outputs/event_eval/val.json --output outputs/event_eval/test.json
```

## Adding a model

```python
from ied_detector.training import BaseIEDModel, register_model

@register_model("temporal_cnn")
class TemporalCNN(BaseIEDModel):
    def __init__(self, n_filters: int = 32, **base_kwargs):
        super().__init__(**base_kwargs)  # window_samples, sfreq, lr, weight_decay, pos_weight
        ...

    def forward(self, x, channel_mask, channel_neighbors=None):  # -> one logit per window, shape (batch,)
        ...
```

Import the module in `ied_detector/training/models/__init__.py` so it registers, set `model.name`, and put
architecture settings in `configs/models/<name>.yaml` (loaded automatically; `model.*` overrides it).
The base class provides masked BCE loss, AdamW, and `val/`/`test/` AUROC, AUPRC and F1 at 0.5.
These are window-level metrics; use `scripts/evaluate_events.py` for event-level results.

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
