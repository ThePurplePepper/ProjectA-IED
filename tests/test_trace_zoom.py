import unittest

from streamlit.testing.v1 import AppTest


class TraceZoomTest(unittest.TestCase):
    def test_padding_conversion_limits_reset_and_stale_events(self) -> None:
        app = AppTest.from_string("""
import streamlit as st
from app.trace_zoom import _apply_zoom

st.session_state.setdefault("trace_zoom_context", "recording:event")
st.session_state.setdefault("trace_zoom_duration", 0.2)
st.button("Apply zoom", on_click=_apply_zoom)
st.number_input("Padding", 0.5, 10.0, 1.0, key="display_padding")
""").run()
        for payload, expected in (
            ({"range": [3.0, 4.7]}, 0.75),
            ({"range": [3.0, 3.3]}, 0.5),
            ({"range": [-20.0, 40.0]}, 10.0),
            ({"reset": True}, 1.0),
            ({"range": [0.0, 8.0], "context": "previous:event"}, 1.0),
        ):
            with self.subTest(payload=payload):
                app.session_state["trace_zoom_bridge"] = {"zoom": {"context": "recording:event", **payload}}
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.number_input[0].value, expected)

    def test_invalid_ranges_report_error_without_changing_padding(self) -> None:
        app = AppTest.from_string("""
import streamlit as st
from app.trace_zoom import _apply_zoom

st.session_state.setdefault("trace_zoom_context", "recording:event")
st.session_state.setdefault("trace_zoom_duration", 0.2)
st.button("Apply zoom", on_click=_apply_zoom)
st.number_input("Padding", 0.5, 10.0, 1.0, key="display_padding")
""").run()
        for bounds in ([2.0, 1.0], [1.0, float("nan")]):
            with self.subTest(bounds=bounds):
                app.session_state["trace_zoom_bridge"] = {
                    "zoom": {"context": "recording:event", "range": bounds},
                }
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("Invalid trace zoom range" in error.value for error in app.error))
                self.assertEqual(app.number_input[0].value, 1.0)


if __name__ == "__main__":
    unittest.main()
