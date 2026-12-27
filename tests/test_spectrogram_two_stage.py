import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ied_detector.training import (
    IEDDataModule,
    SpectrogramCNN,
    channel_layout,
    label_candidate_peaks,
    slice_padded_window,
)
from ied_detector.training.events import candidates_to_events
from ied_detector.training.layout import NO_NEIGHBOR
from ied_detector.training.models.spectrogram_cnn import SpectrogramTransform

REPO_ROOT = Path(__file__).resolve().parents[1]
WINDOW = 250
SFREQ = 250.0


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


foundation = _load("training_foundation_helpers_spec", REPO_ROOT / "tests" / "test_training_foundation.py")


def make_model(**kwargs):
    torch.manual_seed(0)
    m = SpectrogramCNN(window_samples=WINDOW, sfreq=SFREQ, base_channels=8, embed_dim=16, head_hidden=8, **kwargs)
    return m.eval()


class SpectrogramModelTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1)
        self.names = ["LA1", "LA2", "LA3", "RB1", "RB2", "RB4"]
        self.pad = 38  # ~0.15 s at 250 Hz
        self.x = torch.randn(1, len(self.names), WINDOW + 2 * self.pad)
        self.mask = torch.ones(1, len(self.names), dtype=torch.bool)
        self.nb = torch.from_numpy(channel_layout(self.names).neighbors).unsqueeze(0)

    def test_stft_crops_context_padding_to_central_window(self) -> None:
        stft = SpectrogramTransform(window_samples=WINDOW, sfreq=SFREQ, n_fft_ms=256.0, hop_ms=20.0)
        unpadded = stft(torch.randn(4, WINDOW))
        padded = stft(torch.randn(4, WINDOW + 2 * self.pad))
        self.assertEqual(unpadded.shape[1], 2)
        self.assertEqual(padded.shape[1], 2)
        self.assertEqual(unpadded.shape[2], padded.shape[2])
        # Central cropped frame count matches the 1.0 s window (~50-51 frames at 20 ms hop)
        self.assertGreaterEqual(padded.shape[3], 45)
        self.assertLessEqual(padded.shape[3], 55)
        self.assertTrue(torch.isfinite(padded).all())

    def test_shapes_variable_contacts_and_all_masked(self) -> None:
        for pool in ("attention", "mean", "max"):
            m = make_model(pool=pool)
            x = torch.randn(3, 7, WINDOW + 2 * self.pad)
            mask = torch.tensor([[1] * 7, [1] * 3 + [0] * 4, [0] * 7], dtype=torch.bool)
            out = m(x, mask)
            self.assertEqual(out.shape, (3,))
            self.assertTrue(torch.isfinite(out).all())

    def test_padding_does_not_change_predictions(self) -> None:
        for spatial_layers in (0, 1):
            m = make_model(spatial_layers=spatial_layers)
            ref = m(self.x, self.mask, self.nb)
            x = torch.cat([self.x, 100 * torch.randn(1, 3, self.x.shape[-1])], dim=1)
            mask = torch.cat([self.mask, torch.zeros(1, 3, dtype=torch.bool)], dim=1)
            nb = torch.cat([self.nb, torch.tensor([[[0, 1], [2, NO_NEIGHBOR], [5, 4]]])], dim=1)
            torch.testing.assert_close(m(x, mask, nb), ref)
            m_train = make_model(spatial_layers=spatial_layers, dropout=0.0).train()
            torch.testing.assert_close(m_train(x, mask, nb), m_train(self.x, self.mask, self.nb))

    def test_order_invariance_and_contact_attention_weights(self) -> None:
        m = make_model(pool="attention")
        perm = torch.tensor([4, 0, 5, 2, 1, 3])
        torch.testing.assert_close(m(self.x[:, perm], self.mask[:, perm]), m(self.x, self.mask))

        x = torch.cat([self.x, torch.randn(1, 2, self.x.shape[-1])], dim=1)
        mask = torch.cat([self.mask, torch.zeros(1, 2, dtype=torch.bool)], dim=1)
        w = m.contact_weights(x, mask)
        self.assertEqual(w.shape, (1, 8))
        self.assertAlmostEqual(float(w[0, :6].sum()), 1.0, places=5)
        self.assertEqual(float(w[0, 6:].abs().sum()), 0.0)

    def test_compact_parameter_budget(self) -> None:
        m = SpectrogramCNN(window_samples=1000, sfreq=1000.0)
        n_params = sum(p.numel() for p in m.parameters())
        self.assertGreater(n_params, 50_000)
        self.assertLess(n_params, 150_000)


class CandidateDataHelperTest(unittest.TestCase):
    def test_label_candidate_peaks(self) -> None:
        peaks = np.array([1.0, 2.0, 2.35, 5.0, 12.0])
        onsets = np.array([2.05])
        reviewed = [(0.0, 10.0)]
        labels = label_candidate_peaks(peaks, onsets, reviewed, match_tol_sec=0.25, exclusion_tol_sec=0.50)
        # 1.0 -> neg (0), 2.0 -> pos (1), 2.35 -> buffer unknown (-1), 5.0 -> neg (0), 12.0 -> unreviewed (-1)
        np.testing.assert_array_equal(labels, [0, 1, -1, 0, -1])

    def test_slice_padded_window_handles_boundaries(self) -> None:
        data = np.arange(20, dtype=np.float32).reshape(1, 20)
        mid = slice_padded_window(data, start_sample=5, window_samples=6, pad_samples=2)
        np.testing.assert_array_equal(mid[0], np.arange(3, 13))
        left = slice_padded_window(data, start_sample=0, window_samples=4, pad_samples=2)
        np.testing.assert_array_equal(left[0], [0, 0, 0, 1, 2, 3, 4, 5])
        right = slice_padded_window(data, start_sample=17, window_samples=4, pad_samples=2)
        np.testing.assert_array_equal(right[0], [15, 16, 17, 18, 19, 19, 19, 19])

    def test_candidates_to_events(self) -> None:
        centers = np.array([1.0, 1.4, 5.0])
        probs = np.array([0.8, 0.9, 0.2])
        # Distinct peaks 0.4 s apart stay separate when merge_gap_sec=0.0
        np.testing.assert_allclose(candidates_to_events(centers, probs, 0.5, merge_gap_sec=0.0), [1.0, 1.4])
        # Merged when merge_gap_sec=0.5
        merged = candidates_to_events(centers, probs, 0.5, merge_gap_sec=0.5)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(float(merged[0]), (1.0 * 0.8 + 1.4 * 0.9) / 1.7)


class TwoStageEndToEndSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "bids"
        foundation.make_synthetic_bids(self.root)
        self.train = _load("train_script_spec", REPO_ROOT / "scripts" / "train.py")
        self.evaluate = _load("evaluate_events_script_spec", REPO_ROOT / "scripts" / "evaluate_events.py")

    def test_two_stage_datamodule_train_and_cross_paradigm_eval(self) -> None:
        base = foundation.data_config(self.root)
        cand_cfg = {
            **base,
            "sampling_mode": "v4_candidates",
            "context_pad_sec": 0.15,
            "stage1_floor_score": 0.15,
            "stage1_match_tol_sec": 0.25,
            "train_jitter_sec": 0.04,
            "label_tolerance_sec": 0.50,
        }
        dm = IEDDataModule(cand_cfg)
        dm.setup()
        self.assertGreater(len(dm.datasets["train"]), 0)
        batch = next(iter(dm.train_dataloader()))
        self.assertEqual(batch["x"].shape[-1], dm.cfg.input_samples)

        def run_train(model_name: str, data_cfg: dict, extra_model: list[str]) -> dict:
            overrides = [f"{k}={json.dumps(v)}" for k, v in data_cfg.items()]
            return self.train.main([
                *[a for o in overrides for a in ("-o", f"data.{o}")],
                "-o", f"output_dir={self.tmp / 'runs'}",
                "-o", f"run_name={model_name}",
                "-o", f"model.name={model_name}",
                *extra_model,
                "-o", "trainer.max_epochs=1",
                "-o", "trainer.accelerator=cpu",
                "-o", "trainer.enable_progress_bar=false",
                "-o", "trainer.enable_model_summary=false",
                "-o", "wandb.mode=disabled",
            ])

        spec_res = run_train(
            "spectrogram_cnn",
            cand_cfg,
            ["-o", "model.base_channels=8", "-o", "model.embed_dim=16", "-o", "model.head_hidden=8"],
        )
        temp_res = run_train(
            "temporal_cnn",
            base,
            ["-o", "model.n_filters=4", "-o", "model.embed_dim=8", "-o", "model.head_hidden=4"],
        )
        self.assertEqual(
            spec_res["metadata"]["data"]["split_version"],
            temp_res["metadata"]["data"]["split_version"],
        )
        reloaded = SpectrogramCNN.load_from_checkpoint(spec_res["best_checkpoint"]).eval()
        x = torch.randn(2, 3, dm.cfg.input_samples)
        mask = torch.ones(2, 3, dtype=torch.bool)
        self.assertTrue(torch.isfinite(reloaded(x, mask)).all())

        # Cross-paradigm evaluation: compare two-stage spectrogram_cnn & grid temporal_cnn on the exact same split
        val_path = self.tmp / "val.json"
        val = self.evaluate.main([
            "--run", str(spec_res["run_dir"]),
            "--run", str(temp_res["run_dir"]),
            "--partition", "val",
            "--output", str(val_path),
        ])
        self.assertEqual(set(val["methods"]), {"spectrogram_cnn", "temporal_cnn"})
        test = self.evaluate.main([
            "--run", str(spec_res["run_dir"]),
            "--run", str(temp_res["run_dir"]),
            "--partition", "test",
            "--selection", str(val_path),
            "--output", str(self.tmp / "test.json"),
        ])
        for name in ("spectrogram_cnn", "temporal_cnn"):
            self.assertEqual(test["methods"][name]["threshold"], val["methods"][name]["threshold"])


if __name__ == "__main__":
    unittest.main()
