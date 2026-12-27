import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from ied_detector.data_loader import generate_synthetic_recording, write_parquet_recording
from ied_detector.signal_utils import shaft_of


APP = Path(__file__).resolve().parents[1] / "app" / "annotator_gui.py"


def write_edf(path: Path, data: np.ndarray, sfreq: int) -> None:
    def field(value: object, width: int) -> bytes:
        return str(value).encode("ascii").ljust(width, b" ")

    n_channels, n_samples = data.shape
    header = b"".join(
        field(value, width)
        for value, width in (
            ("0", 8), ("test", 80), ("test", 80), ("01.01.01", 8), ("01.01.01", 8),
            (256 + 256 * n_channels, 8), ("", 44), (1, 8), (n_samples / sfreq, 8), (n_channels, 4),
        )
    )
    for values, width in (
        ([f"A{i + 1}" for i in range(n_channels)], 16),
        ([""] * n_channels, 80),
        (["uV"] * n_channels, 8),
        ([-1000] * n_channels, 8),
        ([1000] * n_channels, 8),
        ([-32768] * n_channels, 8),
        ([32767] * n_channels, 8),
        ([""] * n_channels, 80),
        ([n_samples] * n_channels, 8),
        ([""] * n_channels, 32),
    ):
        header += b"".join(field(value, width) for value in values)
    path.write_bytes(header + data.astype("<i2").tobytes())


class AnnotatorSidebarTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        rng = np.random.default_rng(42)
        signal = rng.normal(0, 1000, (2, 256 * 4)).astype(np.int16)
        signal[:, 500:505] += 5000
        write_edf(root / "bids_ieeg.edf", signal, 256)
        (root / "bids_events.tsv").write_text(
            "onset\tduration\ttrial_type\n1.0\t0\tIED\n2.0\t0\tIED\n3.0\t0\tIED\n"
        )
        write_parquet_recording(root / "patient.parquet", signal.astype(float), ["A1", "A2"], 256)
        self.app = AppTest.from_file(APP, default_timeout=60)
        self.app.session_state["data_directory"] = str(root)
        self.app.run()
        self.assertFalse(self.app.exception)
        next(w for w in self.app.sidebar.text_input if w.label == "Annotations directory").set_value(
            str(root / "annotations")
        ).run()
        self.assertFalse(self.app.exception)

    def select_overview(self, prefix: str, selection: dict) -> None:
        app = self.app
        elements = app.dataframe if prefix == "confidence_table:" else app.get("plotly_chart")
        widget = next(e for e in elements if e.key and e.key.startswith(prefix))
        states = app._tree.get_widget_states()
        state = states.widgets.add()
        state.id = widget.proto.id
        state.string_value = json.dumps({"selection": selection})
        app._run(states)
        self.assertFalse(app.exception)

    def overview_table(self):
        return next(e for e in self.app.dataframe if e.key and e.key.startswith("confidence_table:")).value

    def test_trace_display_defaults(self) -> None:
        app = self.app
        self.assertEqual(next(w for w in app.sidebar.number_input if w.label == "Highlighted window (s)").value, 0.2)
        for label, expected in (("Context padding ± (s)", 1.0), ("Gain", 2.0), ("Row height (px)", 36)):
            self.assertEqual(next(w for w in app.sidebar.number_input if w.label == label).value, expected)

        app.slider(key="det_thr_slider").set_value(0.35).run()
        for source in ("Suspected IEDs (Multi-Sign Detector)", "Expert annotations (BIDS events)"):
            with self.subTest(source=source):
                app.sidebar.radio[0].set_value(source).run()
                self.assertFalse(app.exception)
                duration = next(metric for metric in app.metric if metric.label == "Duration (s)")
                self.assertEqual(duration.value, "0.200")
                figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
                trace_plot = next(fig for fig in figures if "ticktext" in fig["layout"].get("yaxis", {}))
                layout = trace_plot["layout"]
                self.assertEqual(layout["yaxis"]["tickfont"]["size"], 16)
                self.assertTrue(layout["yaxis"]["fixedrange"])
                self.assertFalse(layout["xaxis"]["autorange"])
                self.assertEqual(layout["dragmode"], "zoom")
                self.assertEqual(layout["height"], max(300, 36 * len(layout["yaxis"]["ticktext"]) + 120))
                window = layout["shapes"][0]
                self.assertAlmostEqual(window["x1"] - window["x0"], 0.2)
                self.assertAlmostEqual(layout["xaxis"]["range"][0], window["x0"] - 1.0)
                self.assertAlmostEqual(layout["xaxis"]["range"][1], window["x1"] + 1.0)

    def test_display_sections_and_steppers(self) -> None:
        app = self.app
        display = next(e for e in app.sidebar.expander if e.label == "📈 Display")
        filters = next(e for e in app.sidebar.expander if e.label == "🎛️ Filters")
        self.assertEqual(
            [w.label for w in display.number_input],
            ["Highlighted window (s)", "Context padding ± (s)", "Gain", "Row height (px)"],
        )
        self.assertFalse(display.slider)
        self.assertFalse(display.toggle)
        self.assertEqual([w.label for w in filters.slider], ["Bandpass (Hz)"])
        self.assertFalse(filters.radio)
        for key, initial, step in (
            ("display_window", 0.2, 0.05), ("display_padding", 1.0, 0.5),
            ("display_gain", 2.0, 0.1), ("display_row_height", 36, 2),
        ):
            with self.subTest(key=key):
                app.number_input(key=key).increment().run()
                self.assertFalse(app.exception)
                self.assertAlmostEqual(app.number_input(key=key).value, initial + step)
                app.number_input(key=key).decrement().run()
                self.assertFalse(app.exception)
                self.assertAlmostEqual(app.number_input(key=key).value, initial)

    def test_filters_hide_and_restore_settings(self) -> None:
        app = self.app
        app.sidebar.radio[0].set_value("Expert annotations (BIDS events)").run()
        self.assertTrue(app.toggle(key="filter_bipolar").value)
        self.assertEqual(next(w for w in app.sidebar.radio if w.label == "Detector montage (for scoring)").value, "Bipolar")
        self.assertFalse(app.toggle(key="filter_60_hz").value)
        app.slider(key="filter_bandpass_range").set_range(2.0, 80.0).run()
        app.toggle(key="filter_60_hz").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Line frequency: 60 Hz" in c.value for c in app.sidebar.caption))
        overlay = next(w for w in app.sidebar.toggle if w.label == "Overlay unfiltered traces")
        overlay.set_value(True).run()
        app.toggle(key="filter_bandpass").set_value(False).run()
        app.toggle(key="filter_notch").set_value(False).run()
        self.assertFalse(app.exception)
        self.assertNotIn("Bandpass (Hz)", [w.label for w in app.sidebar.slider])
        self.assertNotIn("60 Hz line frequency", [w.label for w in app.sidebar.toggle])
        self.assertTrue(next(w for w in app.sidebar.toggle if w.label == "Overlay unfiltered traces").disabled)
        figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
        trace_plot = next(fig for fig in figures if "ticktext" in fig["layout"].get("yaxis", {}))
        self.assertEqual(len(trace_plot["data"]), len(trace_plot["layout"]["yaxis"]["ticktext"]))

        app.toggle(key="filter_bandpass").set_value(True).run()
        app.toggle(key="filter_notch").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertEqual(tuple(app.slider(key="filter_bandpass_range").value), (2.0, 80.0))
        self.assertTrue(app.toggle(key="filter_60_hz").value)
        self.assertFalse(next(w for w in app.sidebar.toggle if w.label == "Overlay unfiltered traces").disabled)
        figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
        trace_plot = next(fig for fig in figures if "ticktext" in fig["layout"].get("yaxis", {}))
        self.assertEqual(len(trace_plot["data"]), 2 * len(trace_plot["layout"]["yaxis"]["ticktext"]))

        app.toggle(key="filter_bipolar").set_value(False).run()
        self.assertFalse(app.exception)
        figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
        trace_plot = next(fig for fig in figures if "ticktext" in fig["layout"].get("yaxis", {}))
        self.assertEqual({trace["name"] for trace in trace_plot["data"]}, {"A1", "A2"})
        app.toggle(key="filter_bipolar").set_value(True).run()
        self.assertFalse(app.exception)
        figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
        trace_plot = next(fig for fig in figures if "ticktext" in fig["layout"].get("yaxis", {}))
        self.assertTrue(all(trace["name"] == "A1-A2" for trace in trace_plot["data"]))

    def test_recording_source_and_display_controls(self) -> None:
        app = self.app
        self.assertEqual(next(w for w in app.sidebar.radio if w.label == "Detector montage").value, "Bipolar")
        self.assertNotIn("Layout", [w.label for w in app.sidebar.selectbox])
        self.assertNotIn("Fallback sfreq (Hz, 0 = none)", [w.label for w in app.sidebar.number_input])
        self.assertNotIn("Min co-active channels", [w.label for w in app.sidebar.slider])
        self.assertIn("Highlighted window (s)", [w.label for w in app.sidebar.expander[2].number_input])

        app.sidebar.radio[0].set_value("Expert annotations (BIDS events)").run()
        self.assertFalse(app.exception)
        app.sidebar.number_input[0].set_value(0.6).run()
        self.assertFalse(app.exception)
        duration = next(metric for metric in app.metric if metric.label == "Duration (s)")
        self.assertEqual(duration.value, "0.600")

        app.selectbox(key="recording_sel").select_index(1).run()
        app.slider(key="det_thr_slider").set_value(0.35).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertNotIn("Layout", [w.label for w in app.sidebar.selectbox])
        self.assertFalse(any("Parquet format (.parquet files only)" in c.value for c in app.sidebar.caption))
        self.assertTrue(
            {"Time column (optional)", "Channel column (long layout)", "Value column (long layout)"}
            .isdisjoint(w.label for w in app.sidebar.text_input)
        )
        self.assertNotIn("Fallback sfreq (Hz, 0 = none)", [w.label for w in app.sidebar.number_input])
        self.assertEqual(app.sidebar.radio[0].options, ["Suspected IEDs (Multi-Sign Detector)"])
        duration = next(metric for metric in app.metric if metric.label == "Duration (s)")
        self.assertEqual(duration.value, "0.600")
        app.selectbox(key="recording_sel").select_index(0).run()
        self.assertFalse(app.exception)
        self.assertNotIn("Layout", [w.label for w in app.sidebar.selectbox])
        app.selectbox(key="recording_sel").select_index(1).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertNotIn("Layout", [w.label for w in app.sidebar.selectbox])

    def test_stored_bipolar_display_excludes_cross_electrode_pairs(self) -> None:
        names = ["P5-11-P5-12", "P5-12 - P6-1", "P6-1-P6-2"]
        data = np.random.default_rng(42).normal(size=(3, 256 * 4))
        write_parquet_recording(Path(self.tmp.name) / "cross.parquet", data, names, 256)
        self.app.run()
        self.app.selectbox(key="recording_sel").select_index(1).run()
        self.app.slider(key="det_thr_slider").set_value(0.35).run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("Excluded cross-electrode bipolar channels" in w.value for w in self.app.warning))
        channels = next(w for w in self.app.sidebar.multiselect if w.label == "Channels")
        self.assertEqual(set(channels.options), {"P5-11-P5-12", "P6-1-P6-2"})

    def test_channel_display_mode_defaults_and_switches_without_scan(self) -> None:
        app = self.app
        mode = app.radio(key="channel_display_mode")
        self.assertEqual(mode.value, "Event neighborhood")
        neighborhood = app.sidebar.number_input
        size = next(w for w in neighborhood if w.label == "Adjacent contacts per side")
        self.assertEqual(size.value, 1)

        mode.set_value("All selected channels").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="channel_display_mode").value, "All selected channels")
        size = next(w for w in app.sidebar.number_input if w.label == "Adjacent contacts per side")
        self.assertTrue(size.disabled)

    def test_benchmark_and_preset(self) -> None:
        app = self.app
        app.toggle(key="show_preset_stats").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Threshold: 0.60" in c.value for c in app.sidebar.caption))
        self.assertTrue(any("False positives:" in m.value for m in app.sidebar.markdown))
        app.slider(key="det_thr_slider").set_value(0.62).run()
        self.assertEqual(app.selectbox(key="det_preset").value, "Custom")
        self.assertTrue(any("Nearest measured threshold: 0.60" in c.value for c in app.sidebar.caption))
        app.selectbox(key="det_preset").select("Strict (0.80)").run()
        self.assertEqual(app.slider(key="det_thr_slider").value, 0.8)
        self.assertTrue(any("Threshold: 0.80" in c.value for c in app.sidebar.caption))

    def test_expert_chart_selection_navigates_after_other_navigation(self) -> None:
        app = self.app
        app.sidebar.radio[0].set_value("Expert annotations (BIDS events)").run()
        self.assertFalse(app.exception)

        def click_bar(index: int) -> None:
            self.select_overview("confidence_chart:", {
                "points": [{"curve_number": 0, "point_index": index}],
                "point_indices": [index],
                "box": [],
                "lasso": [],
            })

        click_bar(2)
        self.assertEqual(app.session_state["idx"], 2)
        self.assertEqual(next(m for m in app.metric if m.label == "Event").value, "3 / 3")

        app.radio(key="confidence_overview_sort").set_value("Chronological (#1 → #N)").run()
        app.button(key="btn_prev").click().run()
        self.assertEqual(app.session_state["idx"], 1)
        click_bar(2)
        self.assertEqual(app.session_state["idx"], 2)

        app.selectbox(key="recording_sel").select_index(1).run()
        app.selectbox(key="recording_sel").select_index(0).run()
        app.sidebar.radio[0].set_value("Expert annotations (BIDS events)").run()
        self.assertEqual(app.session_state["idx"], 0)
        click_bar(1)
        self.assertEqual(app.session_state["idx"], 1)

    def test_overview_labels_and_navigation_for_each_source(self) -> None:
        app = self.app
        app.slider(key="det_thr_slider").set_value(0.35).run()
        for recording, expert in ((0, False), (0, True), (1, False)):
            with self.subTest(recording=recording, expert=expert):
                app.selectbox(key="recording_sel").select_index(recording).run()
                if expert:
                    app.sidebar.radio[0].set_value("Expert annotations (BIDS events)").run()
                elif recording == 0:
                    app.sidebar.radio[0].set_value("Suspected IEDs (Multi-Sign Detector)").run()
                if not expert:
                    app.slider(key="det_thr_slider").set_value(0.35).run()
                self.assertFalse(app.exception)
                table = self.overview_table()
                self.assertGreater(len(table), 1)
                self.assertTrue((table["Your label"] == "").all())
                self.assertTrue((table["Expert label"] == ("IED" if expert else "")).all())
                self.assertTrue((table["Candidate channels"] == "").all() if expert else
                                (table["Expert channels"] == "").all())
                self.assertTrue(any(("expert events" if expert else "loaded candidates") in e.label
                                    for e in app.expander if "Detector Confidence Overview" in e.label))

                target = int(table.iloc[-1]["#"]) - 1
                self.select_overview("confidence_table:", {"rows": [len(table) - 1]})
                self.assertEqual(app.session_state["idx"], target)
                app.button(key="btn_ied").click().run()
                table = self.overview_table()
                self.assertEqual(table.loc[table["#"] == target + 1, "Your label"].iloc[0], "IED")
                reviewer = next(w for w in app.sidebar.text_input if w.label == "Reviewer")
                old_reviewer = reviewer.value
                reviewer.set_value("another-reviewer").run()
                self.assertTrue((self.overview_table()["Your label"] == "").all())
                next(w for w in app.sidebar.text_input if w.label == "Reviewer").set_value(old_reviewer).run()
                self.assertEqual(
                    self.overview_table().loc[self.overview_table()["#"] == target + 1, "Your label"].iloc[0],
                    "IED",
                )
                self.select_overview("confidence_chart:", {
                    "points": [{"curve_number": 0, "point_index": target}],
                    "point_indices": [target],
                    "box": [],
                    "lasso": [],
                })
                self.assertEqual(app.session_state["idx"], target)
                app.button(key="btn_clear").click().run()
                table = self.overview_table()
                self.assertEqual(table.loc[table["#"] == target + 1, "Your label"].iloc[0], "")

    def test_overview_with_no_candidates(self) -> None:
        app = self.app
        app.slider(key="det_thr_slider").set_value(0.95).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Detector Confidence Overview — 0 loaded events" in e.label for e in app.expander))
        self.assertTrue(any("No event locations available" in e.value for e in app.info))
        self.assertFalse(any(chart.key == "event_location_distribution" for chart in app.get("plotly_chart")))

    def test_event_distribution_tracks_scan_filters_and_recording(self) -> None:
        app = self.app
        generate_synthetic_recording(
            Path(self.tmp.name) / "long.parquet", duration_sec=180, sfreq=256,
            shafts={"P5-": 4, "P6-": 4}, n_spikes=90,
        )
        app.slider(key="det_thr_slider").set_value(0.35).run()
        app.selectbox(key="recording_sel").select_index(1).run()
        self.assertFalse(app.exception)

        def chart_counts() -> Counter:
            chart = next(c for c in app.get("plotly_chart") if c.key == "event_location_distribution")
            figure = json.loads(chart.proto.spec)
            self.assertEqual(figure["layout"]["xaxis"]["categoryarray"], ["P5", "P6"])
            return Counter({
                electrode: count
                for trace in figure["data"] for electrode, count in zip(trace["x"], trace["y"])
            })

        def expected_counts(column: str) -> Counter:
            return Counter(
                shaft_of(channel) for names in self.overview_table()[column]
                for channel in set(names.split(", ")) if channel
            )

        before = chart_counts()
        self.assertEqual(before, expected_counts("Candidate channels"))
        selection = {
            "points": [{"curve_number": 0, "point_index": 0}], "point_indices": [0], "box": [], "lasso": [],
        }
        self.select_overview("event_location_distribution", selection)
        self.assertEqual(app.session_state["distribution_electrode"], "P5")
        detail = next(c for c in app.get("plotly_chart") if c.key == "event_location_contacts:P5")
        figure = json.loads(detail.proto.spec)
        self.assertEqual(figure["layout"]["xaxis"]["title"]["text"], "Contact / bipolar pair")
        self.assertTrue(all(c[0].startswith("P5-") for c in figure["data"][0]["customdata"]))
        self.assertEqual(sum(figure["data"][0]["y"]), before["P5"])
        scan_info = next(w.value for w in app.info if "Scanned **" in w.value)
        next(w for w in app.button if w.label == "⏩ +60s").click().run()
        self.assertFalse(app.exception)
        self.assertNotEqual(next(w.value for w in app.info if "Scanned **" in w.value), scan_info)
        detail = next(c for c in app.get("plotly_chart") if c.key == "event_location_contacts:P5")
        self.assertEqual(
            sum(json.loads(detail.proto.spec)["data"][0]["y"]), expected_counts("Candidate channels")["P5"],
        )
        app.button(key="distribution_back").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(chart_counts(), expected_counts("Candidate channels"))
        self.assertGreater(sum(chart_counts().values()), sum(before.values()))
        self.select_overview("event_location_distribution", selection)
        self.assertEqual(app.session_state["distribution_electrode"], "P5")
        app.button(key="distribution_back").click().run()

        app.radio(key="channel_display_mode").set_value("All selected channels").run()
        self.assertEqual(chart_counts(), expected_counts("Candidate channels"))
        next(w for w in app.sidebar.multiselect if w.label == "Probes / shafts").set_value(["P5"]).run()
        self.assertFalse(app.exception)
        self.assertEqual(chart_counts(), expected_counts("Candidate channels"))
        app.slider(key="det_thr_slider").set_value(0.55).run()
        self.assertFalse(app.exception)
        self.assertEqual(chart_counts(), expected_counts("Candidate channels"))

        self.select_overview("event_location_distribution", selection)
        root = Path(self.tmp.name)
        (root / "dataset_description.json").write_text("{}")
        (root / "derivatives").mkdir()
        (root / "derivatives" / "bids_events_interpretation.tsv").write_text(
            "time_in_sec\tchans\n1.0\tA1 A2\n2.0\tA1\n3.0\tA2\n"
        )
        app.selectbox(key="recording_sel").select_index(0).run()
        app.sidebar.radio[0].set_value("Expert annotations (BIDS events)").run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["distribution_electrode"])
        chart = next(c for c in app.get("plotly_chart") if c.key == "event_location_distribution")
        figure = json.loads(chart.proto.spec)
        self.assertEqual(figure["layout"]["xaxis"]["categoryarray"], ["A"])
        self.assertTrue(any("all loaded expert annotations" in c.value for c in app.caption))
        self.assertEqual(
            Counter({electrode: count for trace in figure["data"]
                     for electrode, count in zip(trace["x"], trace["y"])}),
            expected_counts("Expert channels"),
        )

    def test_falach_classifiers_presets_thresholds_and_stats(self) -> None:
        app = self.app
        model_sel = app.selectbox(key="det_model_sel")
        self.assertEqual(
            list(model_sel.options),
            [
                "v4 Multi-Sign (Unsupervised)",
                "Falach LightGBM (1:1 Undersampled)",
                "Falach LightGBM (Unbalanced Regularized)",
            ],
        )

        # 1) Falach LightGBM (1:1 Undersampled)
        model_sel.select("Falach LightGBM (1:1 Undersampled)").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("ch-epochs scored" in info.value for info in app.info))
        self.assertEqual(app.slider(key="falach_1to1_thr_slider").value, 0.96)
        app.toggle(key="show_falach_1to1_stats").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("Threshold: 0.960" in c.value for c in app.sidebar.caption))
        self.assertTrue(any("PR-AUC **41.4%**" in m.value for m in app.sidebar.markdown))
        app.selectbox(key="falach_1to1_preset").select("Paper ERP 0.80 (Recall 91%)").run()
        self.assertFalse(app.exception)
        self.assertAlmostEqual(app.slider(key="falach_1to1_thr_slider").value, 0.80)
        app.slider(key="falach_1to1_thr_slider").set_value(0.50).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="falach_1to1_preset").value, "Default 0.50 (Recall 95%)")

        # 2) Falach LightGBM (Unbalanced Regularized)
        app.selectbox(key="det_model_sel").select("Falach LightGBM (Unbalanced Regularized)").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("ch-epochs scored" in info.value for info in app.info))
        self.assertAlmostEqual(app.slider(key="falach_unbal_reg_thr_slider").value, 0.10)
        app.toggle(key="show_falach_unbal_reg_stats").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("Threshold: 0.10" in c.value for c in app.sidebar.caption))
        self.assertTrue(any("PR-AUC **44.4%**" in m.value for m in app.sidebar.markdown))
        app.selectbox(key="falach_unbal_reg_preset").select("Max F1 0.50 (Prec 61%)").run()
        self.assertFalse(app.exception)
        self.assertAlmostEqual(app.slider(key="falach_unbal_reg_thr_slider").value, 0.50)
        app.slider(key="falach_unbal_reg_thr_slider").set_value(0.01).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="falach_unbal_reg_preset").value, "Custom")

        # 3) Switch back to v4 seamlessly without threshold range conflicts
        app.selectbox(key="det_model_sel").select("v4 Multi-Sign (Unsupervised)").run()
        self.assertFalse(app.exception)
        self.assertAlmostEqual(app.slider(key="det_thr_slider").value, 0.60)


if __name__ == "__main__":
    unittest.main()
