import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ied_detector.data_loader import write_parquet_recording
from ied_detector.training import IEDDataModule, TinyTestModel, label_windows, load_or_create_split
from ied_detector.training.data import NEGATIVE, POSITIVE, UNKNOWN, make_patient_split

REPO_ROOT = Path(__file__).resolve().parents[1]
FALACH_ROOT = REPO_ROOT / "data" / "ieeg_ieds_bids"
SFREQ = 250.0


def _load_train_script():
    spec = importlib.util.spec_from_file_location("train_script", REPO_ROOT / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_synthetic_bids(root: Path, n_patients: int = 5, duration_sec: float = 40.0) -> None:
    """Tiny BIDS-like dataset (parquet recordings) with spikes at the annotated onsets."""
    rng = np.random.default_rng(0)
    (root / "derivatives").mkdir(parents=True)
    (root / "dataset_description.json").write_text("{}")
    patients = [f"sub-{i:02d}" for i in range(1, n_patients + 1)]
    pd.DataFrame({"participant_id": patients}).to_csv(root / "participants.tsv", sep="\t", index=False)
    spike_t = np.arange(-0.05, 0.15, 1 / SFREQ)
    spike = 8 * np.exp(-((spike_t / 0.01) ** 2)) - 3 * np.exp(-(((spike_t - 0.06) / 0.03) ** 2))
    for p_idx, patient in enumerate(patients):
        n_ch = 3 + p_idx % 3
        ch_names = [f"LA{i}" for i in range(1, n_ch + 1)]
        n = int(duration_sec * SFREQ)
        data = rng.standard_normal((n_ch, n))
        onsets = np.round(np.sort(rng.uniform(2, duration_sec - 2, 12)), 3)
        for onset in onsets:
            i0 = int(onset * SFREQ)
            data[:, i0:i0 + len(spike)] += spike
        ieeg = root / patient / "ieeg"
        write_parquet_recording(ieeg / f"{patient}_task-sleep_ieeg.parquet", data.astype(np.float32), ch_names, SFREQ)
        pd.DataFrame({"onset": onsets, "duration": 0.0, "trial_type": "spike"}).to_csv(
            ieeg / f"{patient}_task-sleep_events.tsv", sep="\t", index=False)
        pd.DataFrame({"time_in_sec": onsets, "annotation": "spike", "chans": "LA1 LA2"}).to_csv(
            root / "derivatives" / f"{patient}_task-sleep_events_interpretation.tsv", sep="\t", index=False)


def data_config(root: Path, **overrides) -> dict:
    cfg = {"root": str(root), "split_path": str(root.parent / "split.json"), "split_seed": 0, "sfreq": SFREQ,
           "val_fraction": 0.2, "test_fraction": 0.2, "h_freq": 80.0, "notch": False, "batch_size": 16}
    return {**cfg, **overrides}


class LabelWindowsTest(unittest.TestCase):
    def test_labeling_rule(self) -> None:
        starts = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        labels = label_windows(starts, 1.0, onsets=np.array([1.5, 3.05]), reviewed=[(0.0, 4.5)],
                               edge_sec=0.1, tolerance_sec=0.25)
        # 1.5 is central in window 1; 3.05 is at the edge of window 3 and near window 2's end.
        np.testing.assert_array_equal(labels, [NEGATIVE, POSITIVE, UNKNOWN, UNKNOWN, UNKNOWN])

    def test_unreviewed_time_is_not_negative(self) -> None:
        starts = np.arange(0.0, 10.0, 1.0)
        labels = label_windows(starts, 1.0, onsets=np.array([2.5]), reviewed=[], edge_sec=0.1, tolerance_sec=0.25)
        self.assertNotIn(NEGATIVE, labels)
        self.assertEqual(labels[2], POSITIVE)


class PatientSplitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.recordings = {f"sub-{i:02d}/rec{j}": f"sub-{i:02d}" for i in range(1, 11) for j in range(2)}

    def test_reproducible_and_disjoint(self) -> None:
        a = make_patient_split(list(self.recordings.values()), 3, 0.2, 0.2)
        self.assertEqual(a, make_patient_split(list(self.recordings.values()), 3, 0.2, 0.2))
        sets = [set(a[k]) for k in ("train", "val", "test")]
        self.assertEqual(sum(map(len, sets)), 10)
        self.assertEqual(len(set.union(*sets)), 10)

        path = self.tmp / "split.json"
        saved = load_or_create_split(path, self.recordings, 3, 0.2, 0.2)
        self.assertEqual(saved["patients"], a)
        self.assertEqual(load_or_create_split(path, self.recordings, 3, 0.2, 0.2), saved)

    def test_rejects_overlap_identity_change_and_param_mismatch(self) -> None:
        path = self.tmp / "split.json"
        split = load_or_create_split(path, self.recordings, 0, 0.2, 0.2)
        with self.assertRaisesRegex(ValueError, "config requests"):
            load_or_create_split(path, self.recordings, 1, 0.2, 0.2)
        with self.assertRaisesRegex(ValueError, "now resolves"):
            load_or_create_split(path, {**self.recordings, "sub-01/rec0": "sub-02"}, 0, 0.2, 0.2)
        with self.assertRaisesRegex(ValueError, "not in the saved split"):
            load_or_create_split(path, {**self.recordings, "sub-99/rec0": "sub-99"}, 0, 0.2, 0.2)
        split["patients"]["val"].append(split["patients"]["train"][0])
        path.write_text(json.dumps(split))
        with self.assertRaisesRegex(ValueError, "appears in both"):
            load_or_create_split(path, self.recordings, 0, 0.2, 0.2)


class DataModuleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "bids"
        make_synthetic_bids(self.root)

    def test_patient_split_and_batches(self) -> None:
        dm = IEDDataModule(data_config(self.root, include_unknown=True))
        dm.setup()
        patients = {name: {r.subject_id for r in ds.recordings} for name, ds in dm.datasets.items()}
        self.assertFalse(patients["train"] & patients["val"] or patients["train"] & patients["test"])

        ds = dm.datasets["train"]
        labels = ds.labels
        self.assertTrue({POSITIVE, NEGATIVE, UNKNOWN} <= set(labels.tolist()))
        batch = next(iter(dm.train_dataloader()))
        self.assertEqual(batch["x"].shape[2], dm.window_samples)
        for b in range(len(batch["y"])):
            rec = ds.recordings[int(batch["recording_index"][b])]
            self.assertEqual(int(batch["channel_mask"][b].sum()), len(rec.ch_names))
            self.assertEqual(batch["channel_names"][b], rec.ch_names)
            self.assertFalse(batch["x"][b, len(rec.ch_names):].any())
            start = int(batch["start_sample"][b])
            self.assertAlmostEqual(float(batch["start_sec"][b]), start / SFREQ)
            np.testing.assert_allclose(batch["x"][b, :len(rec.ch_names)].numpy(),
                                       rec.data[:, start:start + dm.window_samples], rtol=1e-6)
            label = int(rec.labels[np.flatnonzero(np.isclose(rec.starts, float(batch["start_sec"][b])))[0]])
            self.assertEqual(bool(batch["label_mask"][b]), label != UNKNOWN)

        dropped = IEDDataModule(data_config(self.root))
        dropped.setup("fit")
        self.assertNotIn(UNKNOWN, dropped.datasets["train"].labels)

    def test_train_normalization_fitted_on_train_only(self) -> None:
        dm = IEDDataModule(data_config(self.root, normalize="train"))
        dm.setup("fit")
        train_data = np.concatenate([r.data.ravel() for r in dm.datasets["train"].recordings])
        self.assertAlmostEqual(dm.scale[0], float(train_data.mean()), places=4)
        self.assertIs(dm.datasets["val"].scale, dm.scale)


class TrainingSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "bids"
        make_synthetic_bids(self.root)
        self.train = _load_train_script()

    def _run(self, name: str, wandb_mode: str = "disabled") -> dict:
        overrides = [f"{k}={json.dumps(v)}" for k, v in data_config(self.root).items()]
        return self.train.main([
            *[a for o in overrides for a in ("-o", f"data.{o}")],
            "-o", f"output_dir={self.tmp / 'runs'}", "-o", f"run_name={name}", "-o", "seed=7",
            "-o", "trainer.max_epochs=2", "-o", "trainer.accelerator=cpu", "-o", "trainer.enable_progress_bar=false",
            "-o", "trainer.enable_model_summary=false", "-o", f"wandb.mode={wandb_mode}",
        ])

    def test_train_checkpoint_reload_and_determinism(self) -> None:
        first = self._run("a")
        second = self._run("b")
        ckpt_a, ckpt_b = (torch.load(r["best_checkpoint"], weights_only=False) for r in (first, second))
        for key, value in ckpt_a["state_dict"].items():
            torch.testing.assert_close(value, ckpt_b["state_dict"][key])

        model = TinyTestModel.load_from_checkpoint(first["best_checkpoint"])
        self.assertEqual(model.hparams.hidden, 4)
        self.assertGreater(model.hparams.pos_weight, 1.0)
        x, mask = torch.randn(2, 3, model.hparams.window_samples), torch.ones(2, 3, dtype=torch.bool)
        self.assertEqual(model(x, mask).shape, (2,))

        meta = json.loads((first["run_dir"] / "run_metadata.json").read_text())
        self.assertEqual(meta["seed"], 7)
        self.assertEqual(meta["data"]["split_version"], second["metadata"]["data"]["split_version"])
        self.assertIn("torch", meta["libraries"])
        self.assertIn("commit", meta["git"])
        self.assertIsNotNone(meta["checkpoint"]["best"])

    def test_wandb_offline(self) -> None:
        os.environ.setdefault("WANDB_SILENT", "true")
        result = self._run("offline", wandb_mode="offline")
        runs = list((result["run_dir"] / "wandb").glob("offline-run-*"))
        self.assertEqual(len(runs), 1)


@unittest.skipUnless((FALACH_ROOT / "participants.tsv").exists(), "Falach dataset not available")
class FalachDataTest(unittest.TestCase):
    def test_small_real_sample(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        dm = IEDDataModule({"root": str(FALACH_ROOT), "split_path": str(tmp / "split.json"),
                            "subjects": ["sub-03", "sub-04", "sub-23"], "val_fraction": 0.34, "test_fraction": 0.34})
        dm.setup()
        self.assertEqual({len(dm.split["patients"][k]) for k in ("train", "val", "test")}, {1})
        for ds in dm.datasets.values():
            rec = ds.recordings[0]
            self.assertEqual(len(rec.annotations.onsets), len(rec.annotations.event_channels))
            self.assertGreater((ds.labels == POSITIVE).sum(), 0)
            self.assertGreater((ds.labels == NEGATIVE).sum(), 0)
            batch = next(iter(dm.val_dataloader()))
            self.assertEqual(batch["x"].shape[-1], 1000)


if __name__ == "__main__":
    unittest.main()
