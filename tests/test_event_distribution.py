import unittest

import pandas as pd

from ied_detector.event_distribution import event_location_counts


class EventDistributionTest(unittest.TestCase):
    def test_counts_unique_event_channel_associations(self) -> None:
        candidates = pd.DataFrame({
            "event_id": ["e1", "e1", "e2", "e3"],
            "channels": [["P5-11", "P5-11", "P6-1"], ["P5-11"], ["P5-11"], []],
        })
        result = event_location_counts(candidates).set_index("channel")
        self.assertEqual(result["events"].to_dict(), {"P5-11": 2, "P6-1": 1})
        self.assertEqual(result["electrode"].to_dict(), {"P5-11": "P5", "P6-1": "P6"})
        self.assertEqual(result["contact"].to_dict(), {"P5-11": "11", "P6-1": "1"})

    def test_bipolar_pairs_are_not_attributed_to_individual_contacts(self) -> None:
        candidates = pd.DataFrame({
            "event_id": ["e1", "e2"],
            "channels": [["P5-11-P5-12", "P6-1-P6-2"], ["P5-11-P5-12"]],
        })
        result = event_location_counts(candidates).set_index("channel")
        self.assertEqual(result["events"].to_dict(), {"P5-11-P5-12": 2, "P6-1-P6-2": 1})
        self.assertEqual(result["contact"].to_dict(), {"P5-11-P5-12": "11-12", "P6-1-P6-2": "1-2"})
        self.assertEqual(result["electrode"].to_dict(), {"P5-11-P5-12": "P5", "P6-1-P6-2": "P6"})

    def test_empty_and_unknown_locations(self) -> None:
        for candidates in (
            pd.DataFrame(),
            pd.DataFrame({"event_id": ["e1", "e2"], "channels": [[], [""]]}),
        ):
            with self.subTest(candidates=candidates):
                result = event_location_counts(candidates)
                self.assertTrue(result.empty)
                self.assertEqual(list(result), ["electrode", "contact", "channel", "events"])
        result = event_location_counts(pd.DataFrame({
            "event_id": ["e1"], "channels": [["unknown", "P5-12 - P6-1"]],
        })).set_index("channel")
        self.assertEqual(result.loc["unknown", "electrode"], "Unmapped")
        self.assertEqual(result.loc["P5-12 - P6-1", "electrode"], "Cross-electrode")


if __name__ == "__main__":
    unittest.main()
