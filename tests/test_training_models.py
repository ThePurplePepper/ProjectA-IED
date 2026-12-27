import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lightning as L
import numpy as np
import torch

from ied_detector.signal_utils import to_bipolar
from ied_detector.training import IEDDataModule, SpatialCNN, TemporalCNN, channel_layout
from ied_detector.training.events import (EvalRecording, evaluate, match_events, select_threshold, sweep,
                                          windows_to_events)
from ied_detector.training.layout import NO_NEIGHBOR
from ied_detector.training.models.spatial_cnn import gather_neighbors

REPO_ROOT = Path(__file__).resolve().parents[1]
WINDOW = 250
SFREQ = 250.0


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


foundation = _load("training_foundation_helpers", REPO_ROOT / "tests" / "test_training_foundation.py")


def neighbors_of(names):
    layout = channel_layout(names)
    return {n: tuple(names[j] if j >= 0 else None for j in layout.neighbors[i]) for i, n in enumerate(names)}


def model(cls, **kwargs):
    torch.manual_seed(0)
    m = cls(window_samples=WINDOW, sfreq=SFREQ, n_filters=4, embed_dim=8, head_hidden=4, **kwargs)
    return m.eval()


class ChannelLayoutTest(unittest.TestCase):
    def test_monopolar_order_gaps_and_shafts(self) -> None:
        nb = neighbors_of(["RA3", "LA2", "RA1", "LA1", "LA3", "LB4"])
        self.assertEqual(nb["LA2"], ("LA1", "LA3"))  # list position is irrelevant
        self.assertEqual(nb["LA1"], (None, "LA2"))
        self.assertEqual(nb["RA1"], (None, None))  # RA2 missing: no bridge to RA3
        self.assertEqual(nb["RA3"], (None, None))
        self.assertEqual(nb["LA3"], ("LA2", None))  # never crosses to another shaft (LB4)
        self.assertEqual(nb["LB4"], (None, None))

    def test_bipolar_shared_contacts_and_separate_groups(self) -> None:
        names = ["LA1", "LA2", "LA1-LA2", "LA2-LA3", "LA3-LA4", "RA1-RA3", "RA3-RA4", "LH1-LH2", "LH3-LH4"]
        layout = channel_layout(names)
        nb = neighbors_of(names)
        self.assertEqual(nb["LA2-LA3"], ("LA1-LA2", "LA3-LA4"))
        self.assertEqual(nb["LA1-LA2"], (None, "LA2-LA3"))
        self.assertEqual(nb["LA2"], ("LA1", None))  # monopolar never neighbours bipolar
        self.assertEqual(nb["RA1-RA3"], (None, "RA3-RA4"))  # shared physical contact RA3
        self.assertEqual(nb["LH1-LH2"], (None, None))  # LH2-LH3 missing
        self.assertEqual(layout.groups[names.index("LA1-LA2")], "LA:bipolar")
        self.assertEqual(layout.groups[names.index("LA1")], "LA")
        self.assertEqual(layout.unmapped, [])

    def test_computed_bipolar_montage(self) -> None:
        _, names, _ = to_bipolar(np.zeros((5, 4)), ["LA1", "LA2", "LA3", "RA1", "RA3"])
        nb = neighbors_of(names)
        self.assertEqual(nb["LA1-LA2"], (None, "LA2-LA3"))
        self.assertEqual(nb["RA1-RA3"], (None, None))

    def test_unmapped_channels_are_isolated_and_reported(self) -> None:
        names = ["EKG", "LA1-RA1", "LA1", "LA1", "LB1-LB2", "LB1-LB3", "LB2-LB3", "LC1"]
        layout = channel_layout(names)
        self.assertEqual(set(layout.unmapped), {"EKG", "LA1-RA1", "LA1", "LB1-LB2", "LB1-LB3", "LB2-LB3"})
        for name in layout.unmapped:
            i = names.index(name)
            self.assertTrue((layout.neighbors[i] == NO_NEIGHBOR).all())
            self.assertIsNone(layout.groups[i])
        self.assertTrue((layout.neighbors == NO_NEIGHBOR).all())


class ModelTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1)
        self.names = ["LA1", "LA2", "LA3", "RB1", "RB2", "RB4"]
        self.x = torch.randn(1, len(self.names), WINDOW)
        self.mask = torch.ones(1, len(self.names), dtype=torch.bool)
        self.nb = torch.from_numpy(channel_layout(self.names).neighbors).unsqueeze(0)

    def test_shapes_variable_contacts_and_finite(self) -> None:
        for cls in (TemporalCNN, SpatialCNN):
            m = model(cls)
            x = torch.randn(3, 7, WINDOW)
            mask = torch.tensor([[1] * 7, [1] * 3 + [0] * 4, [0] * 7], dtype=torch.bool)
            nb = torch.full((3, 7, 2), NO_NEIGHBOR)
            nb[0, :6] = self.nb[0]
            out = m(x, mask, nb)
            self.assertEqual(out.shape, (3,))
            self.assertTrue(torch.isfinite(out).all())

    def test_padding_does_not_change_predictions(self) -> None:
        for cls in (TemporalCNN, SpatialCNN):
            m = model(cls)
            ref = m(self.x, self.mask, self.nb)
            x = torch.cat([self.x, 100 * torch.randn(1, 3, WINDOW)], dim=1)
            mask = torch.cat([self.mask, torch.zeros(1, 3, dtype=torch.bool)], dim=1)
            nb = torch.cat([self.nb, torch.tensor([[[0, 1], [2, NO_NEIGHBOR], [5, 4]]])], dim=1)
            nb_pointing_at_padding = self.nb.clone()
            nb_pointing_at_padding[0, 2, 1] = 7
            torch.testing.assert_close(m(x, mask, nb), ref)
            torch.testing.assert_close(m(x, mask, torch.cat([nb_pointing_at_padding, nb[:, 6:]], 1)), ref)
            m = model(cls, dropout=0.0).train()  # per-contact norms: no batch statistics in training mode
            torch.testing.assert_close(m(x, mask, nb), m(self.x, self.mask, self.nb))

    def test_temporal_model_ignores_contact_order(self) -> None:
        m = model(TemporalCNN)
        perm = torch.tensor([4, 0, 5, 2, 1, 3])
        torch.testing.assert_close(m(self.x[:, perm], self.mask[:, perm]), m(self.x, self.mask))

    def test_spatial_model_is_order_invariant_given_remapped_neighbors(self) -> None:
        m = model(SpatialCNN)
        perm = [4, 0, 5, 2, 1, 3]
        names = [self.names[i] for i in perm]
        nb = torch.from_numpy(channel_layout(names).neighbors).unsqueeze(0)
        torch.testing.assert_close(m(self.x[:, perm], self.mask, nb), m(self.x, self.mask, self.nb))

    def _mixed(self, m, x):
        from ied_detector.training.models.temporal_cnn import encode_contacts
        return m.mix_contacts(encode_contacts(m.encoder, x, self.mask, m.embed_dim), self.mask, self.nb)[0]

    def test_spatial_layer_respects_shafts_and_gaps(self) -> None:
        m = model(SpatialCNN)
        base = self._mixed(m, self.x)
        x = self.x.clone()
        x[0, self.names.index("RB2")] += 5 * torch.randn(WINDOW)
        changed = (self._mixed(m, x) - base).abs().amax(-1) > 1e-6
        self.assertEqual({n for n, c in zip(self.names, changed) if c}, {"RB1", "RB2"})  # not RB4 (gap), not LA*

        x = self.x.clone()
        x[0, self.names.index("LA2")] += 5 * torch.randn(WINDOW)
        changed = (self._mixed(m, x) - base).abs().amax(-1) > 1e-6
        self.assertEqual({n for n, c in zip(self.names, changed) if c}, {"LA1", "LA2", "LA3"})

    def test_temporal_model_has_no_contact_interaction(self) -> None:
        m = model(TemporalCNN)
        from ied_detector.training.models.temporal_cnn import encode_contacts
        base = encode_contacts(m.encoder, self.x, self.mask, m.embed_dim)
        x = self.x.clone()
        x[0, 1] += 5
        changed = (encode_contacts(m.encoder, x, self.mask, m.embed_dim) - base).abs().amax(-1)[0] > 0
        self.assertEqual(changed.tolist(), [False, True, False, False, False, False])

    def test_spatial_model_requires_neighbors(self) -> None:
        with self.assertRaisesRegex(ValueError, "channel_neighbors"):
            model(SpatialCNN)(self.x, self.mask)

    def test_gather_neighbors_zero_for_missing(self) -> None:
        h = torch.arange(6.0).reshape(1, 3, 2)
        mask = torch.tensor([[True, True, False]])
        nb = torch.tensor([[[NO_NEIGHBOR, 1], [0, 2], [1, NO_NEIGHBOR]]])
        out = gather_neighbors(h, mask, nb)
        torch.testing.assert_close(out[0, 0], torch.tensor([[0.0, 0.0], [2.0, 3.0]]))
        torch.testing.assert_close(out[0, 1], torch.tensor([[0.0, 1.0], [0.0, 0.0]]))  # index 2 is padding
        self.assertFalse(out[0, 2].any())

    def test_extra_parameters_are_modest(self) -> None:
        count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        full = {"window_samples": 1000, "sfreq": 1000.0}
        t, s = count(TemporalCNN(**full)), count(SpatialCNN(**full))
        self.assertEqual((t, s), (60753, 73233))  # documented in configs/models/*.yaml

    def test_loss_ignores_unknown_labels(self) -> None:
        m = model(TemporalCNN, pos_weight=2.0)
        logits = torch.tensor([0.3, -0.5, 1.2], requires_grad=True)
        batch = {"y": torch.tensor([1.0, 0.0, 0.0]), "label_mask": torch.tensor([True, False, True])}
        with mock.patch.object(m, "batch_logits", return_value=logits):
            loss, kept_logits, kept_labels = m._shared_step(batch)
            expected = torch.nn.functional.binary_cross_entropy_with_logits(
                logits[[0, 2]], batch["y"][[0, 2]], pos_weight=torch.tensor(2.0))
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(kept_logits, logits[[0, 2]])
            torch.testing.assert_close(kept_labels, batch["y"][[0, 2]])
            loss.backward()
            self.assertEqual(float(logits.grad[1]), 0.0)
            batch["label_mask"][:] = False
            loss, kept_logits, _ = m._shared_step(batch)
            self.assertEqual(float(loss), 0.0)
            self.assertEqual(kept_logits.numel(), 0)


class DataLayoutTest(unittest.TestCase):
    def test_batches_carry_neighbors_and_review_overrides(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        root = tmp / "bids"
        foundation.make_synthetic_bids(root)
        dm = IEDDataModule(foundation.data_config(root, review_overrides={"sub-01": []}))
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        for b in range(len(batch["y"])):
            c = len(batch["channel_names"][b])
            expected = channel_layout(batch["channel_names"][b]).neighbors
            np.testing.assert_array_equal(batch["channel_neighbors"][b, :c].numpy(), expected)
            self.assertTrue((batch["channel_neighbors"][b, c:] == NO_NEIGHBOR).all())
        recs = {r.subject_id: r for ds in dm.datasets.values() for r in ds.recordings}
        self.assertEqual(recs["sub-01"].annotations.reviewed, [])
        self.assertNotIn(0, set(recs["sub-01"].labels.tolist()))  # unreviewed time is never negative
        self.assertEqual(dm.summary()["review_overrides"], 1)

    def test_unmapped_error_mode(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        root = tmp / "bids"
        foundation.make_synthetic_bids(root)
        IEDDataModule(foundation.data_config(root, reference="bipolar", unmapped_channels="error")).setup("fit")
        with mock.patch("ied_detector.training.data.channel_layout",
                        side_effect=lambda names: channel_layout(["EKG", *names[1:]])):
            with self.assertRaisesRegex(ValueError, "without a within-shaft position"):
                IEDDataModule(foundation.data_config(root, unmapped_channels="error")).setup("fit")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS not available")
    def test_mps_training_and_prediction_preserve_timing_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "bids"
            foundation.make_synthetic_bids(root)
            dm = IEDDataModule(foundation.data_config(root))
            dm.setup("fit")
            dm.setup("predict")
            batch = next(iter(dm.val_dataloader()))
            predict_batch = next(iter(dm.predict_dataloader()))
            transferred = dm.transfer_batch_to_device(batch, torch.device("mps"), 0)
            for key in ("start_sec", "sfreq"):
                self.assertEqual(transferred[key].device.type, "cpu")
                self.assertEqual(transferred[key].dtype, torch.float64)
                torch.testing.assert_close(transferred[key], batch[key], rtol=0, atol=0)
            for key in ("x", "y", "channel_mask", "channel_neighbors", "label_mask"):
                self.assertEqual(transferred[key].device.type, "mps")

            for cls in (TemporalCNN, SpatialCNN):
                with self.subTest(model=cls.__name__):
                    trainer = L.Trainer(
                        accelerator="mps", devices=1, max_epochs=1, limit_train_batches=1,
                        limit_val_batches=1, limit_predict_batches=1, num_sanity_val_steps=1,
                        deterministic=True, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False,
                    )
                    net = model(cls).train()
                    trainer.fit(net, datamodule=dm)
                    outputs = trainer.predict(net, datamodule=dm)
                    self.assertTrue(torch.isfinite(outputs[0]["prob"]).all())
                    self.assertEqual(outputs[0]["start_sec"].dtype, torch.float64)
                    torch.testing.assert_close(outputs[0]["start_sec"], predict_batch["start_sec"], rtol=0, atol=0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS not available")
    def test_deterministic_mps_neighbors_match_cpu(self) -> None:
        h = torch.randn(1, 4, 8, requires_grad=True)
        mask = torch.tensor([[True, True, True, False]])
        neighbors = torch.tensor([[[-1, 1], [0, 2], [1, 3], [2, -1]]])
        expected = gather_neighbors(h, mask, neighbors)
        expected.sum().backward()
        h_mps = h.detach().to("mps").requires_grad_()
        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            actual = gather_neighbors(h_mps, mask.to("mps"), neighbors.to("mps"))
            actual.sum().backward()
        finally:
            torch.use_deterministic_algorithms(deterministic)
        torch.testing.assert_close(actual.cpu(), expected)
        torch.testing.assert_close(h_mps.grad.cpu(), h.grad)


class EventEvaluationTest(unittest.TestCase):
    def test_windows_to_events_merges_overlapping_windows(self) -> None:
        starts = np.arange(0.0, 10.0, 0.5)
        probs = np.zeros_like(starts)
        probs[[4, 5]] = [0.9, 0.9]  # windows [2,3) and [2.5,3.5) -> one event at 2.75
        probs[12] = 0.8  # [6,7) -> 6.5
        np.testing.assert_allclose(windows_to_events(starts, probs, 1.0, 0.5), [2.75, 6.5])
        self.assertEqual(len(windows_to_events(starts, probs, 1.0, 0.95)), 0)
        self.assertEqual(len(windows_to_events(starts, probs, 1.0, 0.5, merge_gap_sec=3.0)), 1)

    def test_match_events_is_one_to_one(self) -> None:
        self.assertEqual(match_events(np.array([1.0, 1.1]), np.array([1.05]), 0.25), (1, 0, 1))
        self.assertEqual(match_events(np.array([1.0]), np.array([0.9, 1.05]), 0.25), (1, 1, 0))
        # closest-first: pred 1.2 takes 1.3, pred 0.95 takes 1.0
        self.assertEqual(match_events(np.array([0.95, 1.2]), np.array([1.0, 1.3]), 0.3), (2, 0, 0))
        self.assertEqual(match_events(np.empty(0), np.array([1.0]), 0.25), (0, 1, 0))

    def test_evaluate_only_counts_reviewed_time(self) -> None:
        recs = [EvalRecording("r", "s", 3600.0, [(0.0, 1800.0)], np.array([10.0, 2000.0]),
                              lambda thr: np.array([10.1, 500.0, 2500.0]) if thr < 0.5 else np.array([10.1]))]
        m = evaluate(recs, 0.3, 0.5)
        self.assertEqual((m["tp"], m["fn"], m["fp"]), (1, 0, 1))
        self.assertAlmostEqual(m["fp_per_hour"], 2.0)
        self.assertEqual(select_threshold(sweep(recs, [0.3, 0.6], 0.5)), 0.6)


class TrainAndEvaluateSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "bids"
        foundation.make_synthetic_bids(self.root)
        self.train = _load("train_script", REPO_ROOT / "scripts" / "train.py")

    def _run(self, model_name: str) -> dict:
        overrides = [f"{k}={json.dumps(v)}" for k, v in foundation.data_config(self.root).items()]
        return self.train.main([
            *[a for o in overrides for a in ("-o", f"data.{o}")],
            "-o", f"output_dir={self.tmp / 'runs'}", "-o", f"run_name={model_name}", "-o", f"model.name={model_name}",
            "-o", "model.n_filters=4", "-o", "model.embed_dim=8", "-o", "model.head_hidden=4",
            "-o", "trainer.max_epochs=1", "-o", "trainer.accelerator=cpu", "-o", "trainer.enable_progress_bar=false",
            "-o", "trainer.enable_model_summary=false", "-o", "wandb.mode=disabled",
        ])

    def test_train_reload_and_event_evaluation(self) -> None:
        results = {}
        for name, cls in (("temporal_cnn", TemporalCNN), ("spatial_cnn", SpatialCNN)):
            results[name] = self._run(name)
            meta = results[name]["metadata"]
            self.assertEqual(meta["model"]["kernel_ms"], [15, 50, 150])  # from configs/models/<name>.yaml
            self.assertGreater(meta["parameters"], 0)
            m = cls.load_from_checkpoint(results[name]["best_checkpoint"]).eval()
            self.assertEqual(m.hparams.embed_dim, 8)
            x, mask = torch.randn(2, 3, m.hparams.window_samples), torch.ones(2, 3, dtype=torch.bool)
            nb = torch.from_numpy(channel_layout(["LA1", "LA2", "LA3"]).neighbors).expand(2, 3, 2)
            self.assertTrue(torch.isfinite(m(x, mask, nb)).all())
        self.assertEqual(results["temporal_cnn"]["metadata"]["data"]["split_version"],
                         results["spatial_cnn"]["metadata"]["data"]["split_version"])
        self.assertGreater(results["spatial_cnn"]["metadata"]["parameters"],
                           results["temporal_cnn"]["metadata"]["parameters"])

        evaluate_script = _load("evaluate_events_script", REPO_ROOT / "scripts" / "evaluate_events.py")
        runs = [a for r in results.values() for a in ("--run", str(r["run_dir"]))]
        val_path = self.tmp / "val.json"
        val = evaluate_script.main([*runs, "--partition", "val", "--output", str(val_path)])
        self.assertEqual(set(val["methods"]), {"temporal_cnn", "spatial_cnn"})
        self.assertGreater(val["annotation_coverage"]["expert_marks"], 0)
        with self.assertRaises(SystemExit):
            evaluate_script.main([*runs, "--partition", "test", "--output", str(self.tmp / "t.json")])
        test = evaluate_script.main([*runs, "--partition", "test", "--selection", str(val_path),
                                     "--output", str(self.tmp / "test.json")])
        for name in results:
            self.assertEqual(test["methods"][name]["threshold"], val["methods"][name]["threshold"])
            self.assertNotIn("sweep", test["methods"][name])


if __name__ == "__main__":
    unittest.main()
