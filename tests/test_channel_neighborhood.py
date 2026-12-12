import unittest

from ied_detector.signal_utils import select_event_neighborhood


class MonopolarNeighborhoodTest(unittest.TestCase):
    def test_rambam_probe_position_and_probe_boundary(self) -> None:
        full = ["P1-1", "P1-2", "P1-3", "P1-4", "P1-5", "P2-1", "P2-2"]
        result = select_event_neighborhood(["P1-4"], full, full, "monopolar", 1)
        self.assertEqual(result.channels, ["P1-3", "P1-4", "P1-5"])

    def test_missing_contact_numbers_use_full_list_position(self) -> None:
        full = ["P1-1", "P1-3", "P1-5", "P1-7"]
        result = select_event_neighborhood(["P1-5"], full, full, "monopolar", 1)
        self.assertEqual(result.channels, ["P1-3", "P1-5", "P1-7"])

    def test_n_zero_multiple_contacts_and_duplicates(self) -> None:
        full = ["P1-1", "P1-2", "P1-3", "P2-1", "P2-2"]
        result = select_event_neighborhood(["P1-1", "P2-2", "P1-1"], full, full, "monopolar", 0)
        self.assertEqual(result.channels, ["P1-1", "P2-2"])

    def test_selection_exclusion_does_not_restore_channels(self) -> None:
        full = ["P1-1", "P1-2", "P1-3", "P2-1"]
        selected = ["P1-1", "P1-3", "P2-1"]
        result = select_event_neighborhood(["P1-2"], full, selected, "monopolar", 1)
        self.assertEqual(result.channels, ["P1-1", "P1-3"])

    def test_unmatched_and_unparseable_fallbacks(self) -> None:
        full = ["P1-1", "P1-2", "misc"]
        result = select_event_neighborhood(["P9-4"], full, full, "monopolar", 2)
        self.assertEqual(result.status, "unmatched")
        self.assertEqual(result.channels, full)

        result = select_event_neighborhood(["misc"], full, ["P1-1", "misc"], "monopolar", 2)
        self.assertEqual(result.channels, ["misc"])

    def test_filter_excludes_every_event_channel(self) -> None:
        result = select_event_neighborhood(
            ["P1-2"],
            ["P1-1", "P1-2", "P1-3"],
            ["P1-1", "P1-3"],
            "monopolar",
            0,
        )
        self.assertEqual(result.status, "filter_excluded")
        self.assertEqual(result.channels, [])


class BipolarNeighborhoodTest(unittest.TestCase):
    def test_precomputed_pair_neighbor_and_probe_boundary(self) -> None:
        full = ["P1-1-P1-2", "P1-2-P1-3", "P1-3-P1-4", "P2-1-P2-2"]
        result = select_event_neighborhood(
            ["P1-2-P1-3"],
            full,
            full,
            "bipolar",
            1,
        )
        self.assertEqual(
            result.channels,
            ["P1-1-P1-2", "P1-2-P1-3", "P1-3-P1-4"],
        )

    def test_computed_pairs_do_not_cross_selection_gap(self) -> None:
        full = ["P1-1", "P1-2", "P1-3", "P1-4"]
        selected = ["P1-1", "P1-3", "P1-4"]
        result = select_event_neighborhood(
            ["P1-3"],
            full,
            selected,
            "bipolar",
            1,
            computed_bipolar=True,
        )
        self.assertEqual(result.channels, ["P1-3-P1-4"])

    def test_computed_pair_event_maps_to_constituent_pair(self) -> None:
        full = ["P1-1", "P1-2", "P1-3"]
        result = select_event_neighborhood(
            ["P1-1-P1-2"],
            full,
            full,
            "bipolar",
            0,
            computed_bipolar=True,
        )
        self.assertEqual(result.channels, ["P1-1-P1-2"])

    def test_precomputed_contact_maps_to_containing_pairs(self) -> None:
        full = ["P1-1-P1-2", "P1-2-P1-3", "P1-3-P1-4"]
        result = select_event_neighborhood(["P1-3"], full, full, "bipolar", 0)
        self.assertEqual(result.channels, ["P1-2-P1-3", "P1-3-P1-4"])


if __name__ == "__main__":
    unittest.main()
