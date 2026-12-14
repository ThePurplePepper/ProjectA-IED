"""Synchronize Plotly time-axis interactions with the trace padding control."""

import math

import streamlit as st
import streamlit.components.v2 as components


TRACE_ZOOM_JS = """
export default function(component) {
    const { data, setTriggerValue } = component;
    // Streamlit can invoke the renderer again with new data before unmounting it.
    if (window.__iedTraceZoomCleanup) window.__iedTraceZoomCleanup();
    let plot = null;
    let timer = null;
    const send = (payload) => {
        clearTimeout(timer);
        timer = setTimeout(() => {
            setTriggerValue("zoom", { ...payload, context: data.context });
        }, 200);
    };
    const reset = () => send({ reset: true });
    const onRelayout = (change) => {
        if (change["xaxis.autorange"] === true) {
            reset();
            return;
        }
        const range = change["xaxis.range"] ||
            [change["xaxis.range[0]"], change["xaxis.range[1]"]];
        if (!range.every(Number.isFinite) || range[1] <= range[0]) return;
        const expected = [data.onset - data.padding, data.onset + data.duration + data.padding];
        if (range.every((value, i) => Math.abs(value - expected[i]) < 0.000001)) return;
        send({ range });
    };
    const onClick = (event) => {
        if (!event.target.closest('[data-attr="zoom"][data-val="reset"]')) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        reset();
    };
    const onDoubleClick = (event) => {
        event.preventDefault();
        event.stopImmediatePropagation();
        reset();
    };
    const bind = () => {
        const candidate = document.querySelector(".st-key-trace_viewer .js-plotly-plot");
        if (!candidate || typeof candidate.on !== "function" || candidate === plot) return;
        unbind();
        plot = candidate;
        plot.on("plotly_relayout", onRelayout);
        plot.addEventListener("click", onClick, true);
        plot.addEventListener("dblclick", onDoubleClick, true);
    };
    const unbind = () => {
        if (!plot) return;
        // Plotly.purge removes its event API before Streamlit unmounts the bridge.
        if (typeof plot.removeListener === "function") {
            plot.removeListener("plotly_relayout", onRelayout);
        }
        plot.removeEventListener("click", onClick, true);
        plot.removeEventListener("dblclick", onDoubleClick, true);
        plot = null;
    };
    const observer = new MutationObserver(bind);
    observer.observe(document.body, { childList: true, subtree: true });
    bind();
    const cleanup = () => {
        observer.disconnect();
        clearTimeout(timer);
        unbind();
        if (window.__iedTraceZoomCleanup === cleanup) delete window.__iedTraceZoomCleanup;
    };
    window.__iedTraceZoomCleanup = cleanup;
    return cleanup;
}
"""

_zoom_bridge = components.component("ied_trace_zoom", js=TRACE_ZOOM_JS)


def _apply_zoom() -> None:
    payload = st.session_state["trace_zoom_bridge"]["zoom"]
    if payload["context"] != st.session_state.get("trace_zoom_context"):
        return
    if payload.get("reset"):
        padding = 1.0
    else:
        start, stop = payload["range"]
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (start, stop)) or stop <= start:
            st.error("Invalid trace zoom range. Reset the trace view and try again.")
            return
        duration = st.session_state["trace_zoom_duration"]
        padding = round(min(10.0, max(0.5, (stop - start - duration) / 2)), 2)
    st.session_state.display_padding = padding
    st.session_state.trace_zoom_revision = st.session_state.get("trace_zoom_revision", 0) + 1


def trace_zoom_bridge(context: str, onset: float, duration: float, padding: float) -> None:
    st.session_state.trace_zoom_context = context
    st.session_state.trace_zoom_duration = duration
    _zoom_bridge(
        key="trace_zoom_bridge",
        data=dict(context=context, onset=onset, duration=duration, padding=padding),
        on_zoom_change=_apply_zoom,
        height=0,
    )
