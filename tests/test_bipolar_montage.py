import unittest

import numpy as np

from ied_detector.detector import DetectorConfig, _preprocess_chunk
from ied_detector.signal_utils import is_bipolar_name, is_within_shaft_bipolar, to_bipolar


class BipolarMontageTest(unittest.TestCase):
    def test_computed_pairs_stay_within_electrodes(self) -> None:
        for names, pairs in (
            (["P5-11", "P5-12", "P6-1", "P6-2"], [("P5-11", "P5-12"), ("P6-1", "P6-2")]),
            (["LA1", "LA2", "LB1", "LB2"], [("LA1", "LA2"), ("LB1", "LB2")]),
        ):
            with self.subTest(names=names):
                data = np.arange(32).reshape(4, 8)
                result, result_names, result_pairs = to_bipolar(data, names)
                self.assertEqual(result_pairs, pairs)
                self.assertEqual(result_names, [f"{a}-{b}" for a, b in pairs])
                np.testing.assert_array_equal(result, data[[0, 2]] - data[[1, 3]])

    def test_stored_pair_validation(self) -> None:
        for name, valid in (
            ("P5-11-P5-12", True), ("P6-1 - P6-2", True), ("LA1-LA2", True),
            ("P5-12 - P6-1", False), ("LA2-LB1", False), ("P5-12", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(is_within_shaft_bipolar(name), valid)
        self.assertTrue(is_bipolar_name("P5-12 - P6-1"))

    def test_detector_excludes_stored_cross_electrode_pairs(self) -> None:
        for names, expected_names, expected_indices in (
            (["P5-11-P5-12", "P5-12 - P6-1", "P6-1-P6-2"],
             ["P5-11-P5-12", "P6-1-P6-2"], [0, 2]),
            (["P5-12 - P6-1"], [], []),
        ):
            with self.subTest(names=names):
                data = np.arange(len(names) * 8).reshape(len(names), 8)
                result, result_names, _, _ = _preprocess_chunk(data, names, 256, DetectorConfig(bipolar=True))
                self.assertEqual(result_names, expected_names)
                np.testing.assert_array_equal(result, data[expected_indices])

    def test_detector_computes_safe_pairs_when_only_stored_pairs_are_invalid(self) -> None:
        names = ["P5-11", "P5-12", "P6-1", "P6-2", "P5-12 - P6-1"]
        data = np.arange(40).reshape(5, 8)
        result, result_names, _, _ = _preprocess_chunk(data, names, 256, DetectorConfig(bipolar=True))
        self.assertEqual(result_names, ["P5-11-P5-12", "P6-1-P6-2"])
        np.testing.assert_array_equal(result, data[[0, 2]] - data[[1, 3]])


if __name__ == "__main__":
    unittest.main()
