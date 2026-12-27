"""Interactive sEEG/iEEG IED annotation GUI.

Run with:  uv run streamlit run app/annotator_gui.py
"""

from __future__ import annotations

import getpass
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.colors import qualitative
from brain_view import TEMPLATE_NOTE, brain_figure, cortex_traces, electrode_traces, subcortical_traces
from trace_zoom import trace_zoom_bridge

from ied_detector.annotation_store import LABELS, AnnotationStore
from ied_detector.data_loader import (
    Recording,
    RecordingInfo,
    discover_recordings,
    generate_synthetic_recording,
    load_recording,
)
from ied_detector.detector import (
    SIGN_LABELS,
    SIGN_NAMES,
    DetectorConfig,
    deduplicate_candidates,
    empty_candidates_df,
    rescore_candidates,
    scan_chunk,
    score_events,
)
from ied_detector.displayer import BidsEventsDisplayer
from ied_detector.event_distribution import event_location_counts
from ied_detector.falach_lgbm import (
    FALACH_VARIANT_1TO1,
    FALACH_VARIANT_UNBAL_REG,
    FalachConfig,
    empty_falach_epoch_df,
    falach_epochs_to_candidates,
    get_or_train_falach_booster,
    score_falach_chunk,
)
from ied_detector.signal_utils import (
    bandpass,
    bipolar_pairs,
    bipolar_parts,
    group_by_shaft,
    is_bipolar_name,
    is_within_shaft_bipolar,
    notch,
    robust_scale,
    select_event_neighborhood,
    shaft_of,
    spectral_summary,
    to_bipolar,
)
from ied_detector.spatial import (
    BrainAssets,
    assign_regions,
    channel_positions,
    filter_channels_spatially,
    find_electrodes_file,
    hemisphere_of,
    load_brain_assets,
    load_electrodes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BRAIN_ASSET_DIR = REPO_ROOT / ".cache" / "brain_assets"
HEMI_CHOICES = {"Both": None, "Left": ["L"], "Right": ["R"]}
SPATIAL_HELP = (
    "Intersected with **Probes / shafts**: a channel is listed only if its shaft is selected AND it matches "
    "the hemisphere/region filters. Channels without electrode coordinates are excluded while a spatial filter "
    "is active. Regions: Harvard-Oxford atlas (MNI152); contacts outside grey matter take the nearest region "
    "within 5 mm. Bipolar channels match a region if either contact lies in it."
)
FILTER_MARGIN_SEC = 1.0
EVENT_COLOR = "#d62728"
TRACE_COLOR = "#1f2a44"
RAW_OVERLAY_COLOR = "rgba(150, 150, 150, 0.6)"
TRACE_SPACING_STD = 8.0
LABEL_ICONS = {"IED": "🔴", "Non-IED": "🟢", "Uncertain": "🟡"}
LABEL_SHORTCUTS = {"IED": "1", "Non-IED": "2", "Uncertain": "3"}
SOURCE_DETECTOR = "Suspected IEDs (Multi-Sign Detector)"
SOURCE_EXPERT = "Expert annotations (BIDS events)"
MODEL_V4 = "v4 Multi-Sign (Unsupervised)"
MODEL_FALACH_1TO1 = "Falach LightGBM (1:1 Undersampled)"
MODEL_FALACH_UNBAL_REG = "Falach LightGBM (Unbalanced Regularized)"
DETECTOR_MODELS: tuple[str, ...] = (MODEL_V4, MODEL_FALACH_1TO1, MODEL_FALACH_UNBAL_REG)
FALACH_MODEL_TO_VARIANT: dict[str, str] = {
    MODEL_FALACH_1TO1: FALACH_VARIANT_1TO1,
    MODEL_FALACH_UNBAL_REG: FALACH_VARIANT_UNBAL_REG,
}
DETECTOR_PRESETS: dict[str, float | None] = {
    "Max Recall (0.55)": 0.55,
    "High Recall (0.60)": 0.60,
    "Balanced (0.70)": 0.70,
    "Strict (0.80)": 0.80,
    "Ultra-Strict (0.85)": 0.85,
    "Custom": None,
}
FALACH_1TO1_PRESETS: dict[str, float | None] = {
    "Default 0.50 (Recall 95%)": 0.500,
    "Paper ERP 0.80 (Recall 91%)": 0.800,
    "High Recall 0.92 (Recall 87%)": 0.920,
    "Balanced 0.96 (Recall 82%)": 0.960,
    "Strict 0.98 (Recall 76%)": 0.980,
    "Max F1 0.993 (Prec 54%)": 0.993,
    "Custom": None,
}
FALACH_UNBAL_REG_PRESETS: dict[str, float | None] = {
    "Max Recall 0.02 (Recall 90%)": 0.02,
    "High Recall 0.05 (Recall 86%)": 0.05,
    "Balanced 0.10 (Recall 82%)": 0.10,
    "Strict 0.20 (Recall 74%)": 0.20,
    "Max F1 0.50 (Prec 61%)": 0.50,
    "Ultra-Strict 0.70 (Prec 74%)": 0.70,
    "Custom": None,
}
# Exact v4 25-subject BIDS benchmark stats (76.7 min, 853 expert IEDs, smooth spatial locality, +/-0.25s).
BIDS_BENCHMARK_STATS: dict[float, dict[str, float]] = {
    0.35: dict(rec=0.970, rec50=0.988, subj=0.981, prec=0.077, f1=0.143, tp_m=10.8, fp_m=128.4, tp_fp=0.08, fp_tp=11.91),
    0.45: dict(rec=0.952, rec50=0.973, subj=0.973, prec=0.110, f1=0.197, tp_m=10.6, fp_m=85.7, tp_fp=0.12, fp_tp=8.10),
    0.50: dict(rec=0.937, rec50=0.965, subj=0.967, prec=0.134, f1=0.235, tp_m=10.4, fp_m=67.2, tp_fp=0.15, fp_tp=6.45),
    0.55: dict(rec=0.919, rec50=0.943, subj=0.953, prec=0.164, f1=0.278, tp_m=10.2, fp_m=52.3, tp_fp=0.20, fp_tp=5.11),
    0.60: dict(rec=0.897, rec50=0.916, subj=0.937, prec=0.199, f1=0.326, tp_m=10.0, fp_m=40.1, tp_fp=0.25, fp_tp=4.02),
    0.65: dict(rec=0.876, rec50=0.893, subj=0.918, prec=0.245, f1=0.383, tp_m=9.7, fp_m=30.0, tp_fp=0.32, fp_tp=3.08),
    0.70: dict(rec=0.851, rec50=0.864, subj=0.902, prec=0.303, f1=0.447, tp_m=9.5, fp_m=21.8, tp_fp=0.43, fp_tp=2.30),
    0.75: dict(rec=0.802, rec50=0.818, subj=0.863, prec=0.367, f1=0.504, tp_m=8.9, fp_m=15.4, tp_fp=0.58, fp_tp=1.72),
    0.80: dict(rec=0.756, rec50=0.770, subj=0.811, prec=0.465, f1=0.576, tp_m=8.4, fp_m=9.7, tp_fp=0.87, fp_tp=1.15),
    0.85: dict(rec=0.680, rec50=0.691, subj=0.697, prec=0.614, f1=0.645, tp_m=7.6, fp_m=4.8, tp_fp=1.59, fp_tp=0.63),
}
# Exact 25-subject LOSO BIDS event-level stats (all 827 monopolar ch, 76.7 min, 853 expert IEDs).
FALACH_1TO1_BENCHMARK_STATS: dict[float, dict[str, float]] = {
    0.500: dict(rec=0.948, rec50=0.959, subj=0.973, prec=0.116, f1=0.207, tp_m=10.5, fp_m=80.2, tp_fp=0.13, fp_tp=7.60),
    0.700: dict(rec=0.927, rec50=0.941, subj=0.950, prec=0.149, f1=0.257, tp_m=10.3, fp_m=59.0, tp_fp=0.17, fp_tp=5.72),
    0.800: dict(rec=0.912, rec50=0.926, subj=0.943, prec=0.177, f1=0.296, tp_m=10.1, fp_m=47.2, tp_fp=0.22, fp_tp=4.65),
    0.850: dict(rec=0.893, rec50=0.910, subj=0.930, prec=0.197, f1=0.323, tp_m=9.9, fp_m=40.4, tp_fp=0.25, fp_tp=4.07),
    0.900: dict(rec=0.878, rec50=0.894, subj=0.920, prec=0.231, f1=0.366, tp_m=9.8, fp_m=32.5, tp_fp=0.30, fp_tp=3.33),
    0.920: dict(rec=0.868, rec50=0.885, subj=0.911, prec=0.253, f1=0.392, tp_m=9.6, fp_m=28.4, tp_fp=0.34, fp_tp=2.95),
    0.950: dict(rec=0.830, rec50=0.845, subj=0.869, prec=0.296, f1=0.436, tp_m=9.2, fp_m=22.0, tp_fp=0.42, fp_tp=2.38),
    0.960: dict(rec=0.815, rec50=0.829, subj=0.845, prec=0.318, f1=0.458, tp_m=9.1, fp_m=19.4, tp_fp=0.47, fp_tp=2.14),
    0.980: dict(rec=0.762, rec50=0.775, subj=0.797, prec=0.400, f1=0.525, tp_m=8.5, fp_m=12.7, tp_fp=0.67, fp_tp=1.50),
    0.990: dict(rec=0.678, rec50=0.687, subj=0.701, prec=0.491, f1=0.569, tp_m=7.5, fp_m=7.8, tp_fp=0.96, fp_tp=1.04),
    0.993: dict(rec=0.630, rec50=0.640, subj=0.661, prec=0.535, f1=0.579, tp_m=7.0, fp_m=6.1, tp_fp=1.15, fp_tp=0.87),
}
FALACH_UNBAL_REG_BENCHMARK_STATS: dict[float, dict[str, float]] = {
    0.020: dict(rec=0.902, rec50=0.920, subj=0.947, prec=0.182, f1=0.302, tp_m=10.0, fp_m=45.2, tp_fp=0.22, fp_tp=4.50),
    0.050: dict(rec=0.856, rec50=0.869, subj=0.919, prec=0.255, f1=0.393, tp_m=9.5, fp_m=27.7, tp_fp=0.34, fp_tp=2.92),
    0.100: dict(rec=0.815, rec50=0.830, subj=0.869, prec=0.337, f1=0.477, tp_m=9.1, fp_m=17.8, tp_fp=0.51, fp_tp=1.97),
    0.150: dict(rec=0.769, rec50=0.784, subj=0.829, prec=0.391, f1=0.519, tp_m=8.6, fp_m=13.3, tp_fp=0.64, fp_tp=1.56),
    0.200: dict(rec=0.742, rec50=0.755, subj=0.798, prec=0.435, f1=0.549, tp_m=8.3, fp_m=10.7, tp_fp=0.77, fp_tp=1.30),
    0.300: dict(rec=0.699, rec50=0.710, subj=0.737, prec=0.504, f1=0.586, tp_m=7.8, fp_m=7.6, tp_fp=1.02, fp_tp=0.98),
    0.400: dict(rec=0.647, rec50=0.654, subj=0.683, prec=0.558, f1=0.599, tp_m=7.2, fp_m=5.7, tp_fp=1.26, fp_tp=0.79),
    0.500: dict(rec=0.607, rec50=0.615, subj=0.649, prec=0.609, f1=0.608, tp_m=6.8, fp_m=4.3, tp_fp=1.56, fp_tp=0.64),
    0.600: dict(rec=0.526, rec50=0.533, subj=0.560, prec=0.677, f1=0.592, tp_m=5.9, fp_m=2.8, tp_fp=2.10, fp_tp=0.48),
    0.700: dict(rec=0.395, rec50=0.402, subj=0.436, prec=0.739, f1=0.515, tp_m=4.4, fp_m=1.6, tp_fp=2.83, fp_tp=0.35),
    0.800: dict(rec=0.208, rec50=0.212, subj=0.235, prec=0.756, f1=0.326, tp_m=2.3, fp_m=0.7, tp_fp=3.11, fp_tp=0.32),
}
MODEL_SPECS: dict[str, dict] = {
    MODEL_V4: dict(
        presets=DETECTOR_PRESETS,
        default_preset="High Recall (0.60)",
        default_thr=0.60,
        min_thr=0.35,
        max_thr=0.95,
        step=0.01,
        decimals=2,
        preset_key="det_preset",
        slider_key="det_thr_slider",
        stats_key="show_preset_stats",
        stats=BIDS_BENCHMARK_STATS,
        stats_note="Results use the benchmark's default detector settings.",
        epoch_summary=None,
        tiers=((0.60, "0.60 High Rec"), (0.70, "0.70 Balanced"), (0.80, "0.80 Strict")),
    ),
    MODEL_FALACH_1TO1: dict(
        presets=FALACH_1TO1_PRESETS,
        default_preset="Balanced 0.96 (Recall 82%)",
        default_thr=0.960,
        min_thr=0.500,
        max_thr=0.995,
        step=0.001,
        decimals=3,
        preset_key="falach_1to1_preset",
        slider_key="falach_1to1_thr_slider",
        stats_key="show_falach_1to1_stats",
        stats=FALACH_1TO1_BENCHMARK_STATS,
        stats_note="25-fold LOSO · all 827 monopolar channels · 1:1 RandomUnderSampler(42).",
        epoch_summary="Epoch LOSO (all 827 ch): ROC-AUC **96.7%** · PR-AUC **41.4%** · Max Event F1 **0.579**",
        tiers=((0.80, "0.80 Paper ERP"), (0.96, "0.96 Balanced"), (0.99, "0.99 Strict")),
    ),
    MODEL_FALACH_UNBAL_REG: dict(
        presets=FALACH_UNBAL_REG_PRESETS,
        default_preset="Balanced 0.10 (Recall 82%)",
        default_thr=0.10,
        min_thr=0.01,
        max_thr=0.90,
        step=0.01,
        decimals=2,
        preset_key="falach_unbal_reg_preset",
        slider_key="falach_unbal_reg_thr_slider",
        stats_key="show_falach_unbal_reg_stats",
        stats=FALACH_UNBAL_REG_BENCHMARK_STATS,
        stats_note="25-fold LOSO · all 827 monopolar channels · unbalanced regularized LightGBM.",
        epoch_summary="Epoch LOSO (all 827 ch): ROC-AUC **97.4%** · PR-AUC **44.4%** · Max Event F1 **0.608**",
        tiers=((0.05, "0.05 High Rec"), (0.15, "0.15 Strict"), (0.50, "0.50 Max F1")),
    ),
}

st.set_page_config(page_title="IED Annotator", page_icon="🧠", layout="wide")
# 1. Force LTR layout & React Aria locale (fixes RTL slider inversion on Hebrew browsers).
# 2. Sticky status bar (keeps patient top-left & color-coded confidence visible while scrolling).
# 3. Clickable left y-axis channel labels on 2D trace plots (scales with zoom; hides right legend).
st.markdown(
    """
    <style>
    html, body, .stApp, [data-testid="stSidebar"], [data-testid="stSlider"], [data-rac] {
        direction: ltr !important;
    }
    div[data-testid="stElementContainer"]:has(.ied-sticky-bar) {
        position: sticky !important;
        top: 3.1rem;
        z-index: 990;
    }
    .ied-sticky-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        flex-wrap: wrap;
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 6px 12px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.10);
        margin-bottom: 6px;
    }
    .ied-sticky-left {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
        font-size: 0.85rem;
        color: #0f172a;
    }
    .ied-patient-pill {
        font-weight: 700;
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 6px;
        padding: 2px 7px;
    }
    .ied-sticky-right {
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .ied-conf-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-weight: 700;
        font-size: 0.85rem;
        border-radius: 999px;
        padding: 2px 10px;
        border: 1.5px solid;
    }
    .ied-conf-bar {
        width: 40px;
        height: 6px;
        background: rgba(15, 23, 42, 0.12);
        border-radius: 999px;
        overflow: hidden;
        display: inline-block;
    }
    .ied-conf-bar > span {
        display: block;
        height: 100%;
        border-radius: 999px;
    }
    .ied-label-pill {
        font-size: 0.82rem;
        font-weight: 600;
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 999px;
        padding: 2px 8px;
        color: #334155;
    }
    .st-key-display_controls [data-testid="stNumberInputContainer"] {
        border: none;
        border-radius: 0;
        background: transparent;
        box-shadow: none;
        padding: 0;
        height: 72px;
        width: 184px;
        gap: 12px;
        align-items: center;
        overflow: visible;
    }
    .st-key-display_controls [data-testid="stNumberInputField"] {
        order: 1;
        flex: 0 0 72px;
        width: 72px;
        height: 72px;
        padding: 0;
        text-align: center;
        border: 1px solid rgba(128, 128, 128, 0.4);
        border-radius: 50%;
        background: rgba(128, 128, 128, 0.1);
        font-size: 1rem;
        font-weight: 600;
    }
    .st-key-display_controls [data-testid="stNumberInputContainer"] > div:has(> button) {
        display: contents;
    }
    .st-key-display_controls [data-testid="stNumberInputContainer"] button {
        flex: 0 0 40px;
        width: 40px;
        height: 40px;
        border: 1px solid rgba(128, 128, 128, 0.4);
        border-radius: 50%;
    }
    .st-key-display_controls [data-testid="stNumberInputStepDown"] { order: 0; }
    .st-key-display_controls [data-testid="stNumberInputStepUp"] { order: 2; }
    .st-key-display_controls [data-testid="stNumberInputField"]:focus-visible {
        outline: 2px solid currentColor;
        outline-offset: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
components.html(
    """
    <script>
    (function () {
        const win = window.parent;
        const doc = win.document;

        function forceLtr() {
            try {
                const sym = win.Symbol.for("react-aria.i18n.locale");
                if (win[sym] !== "en-US") {
                    win[sym] = "en-US";
                    win.dispatchEvent(new win.Event("languagechange"));
                }
            } catch (e) {}
        }

        function syncYAxisToggles(gd) {
            if (!gd || !gd.data) return;
            const yticks = gd.querySelectorAll(".ytick text");
            if (!yticks.length) return;

            // Keep Plotly's legend invisible (opacity 0 keeps bbox intact for dragElement) on 2D trace plots.
            const legend = gd.querySelector(".legend");
            if (legend) {
                legend.style.opacity = "0";
                legend.style.pointerEvents = "none";
            }

            const hidden = new Set();
            for (const tr of gd.data) {
                if (tr && tr.legendgroup && tr.visible === "legendonly") {
                    hidden.add(String(tr.legendgroup));
                }
            }

            yticks.forEach((txt) => {
                const chName = (txt.textContent || "").trim();
                if (!chName) return;
                txt.style.cursor = "pointer";
                txt.style.pointerEvents = "all";
                txt.style.userSelect = "none";
                const isOff = hidden.has(chName);
                txt.style.opacity = isOff ? "0.32" : "1";
                txt.style.textDecoration = isOff ? "line-through" : "none";

                if (!txt.dataset.iedToggleBound) {
                    txt.dataset.iedToggleBound = "1";
                    txt.addEventListener("click", (ev) => {
                        ev.stopPropagation();
                        const name = (txt.textContent || "").trim();
                        const traces = gd.querySelectorAll(".legend g.traces");
                        for (const g of traces) {
                            const lt = g.querySelector(".legendtext");
                            if (lt && (lt.textContent || "").trim() === name) {
                                const toggle = g.querySelector("rect.legendtoggle") || g;
                                const rect = toggle.getBoundingClientRect();
                                const cx = rect.left + rect.width / 2;
                                const cy = rect.top + rect.height / 2;
                                // Plotly's legend uses dragElement (mousedown + mouseup within drag threshold).
                                const base = { bubbles: true, cancelable: true, button: 0, clientX: cx, clientY: cy, view: win };
                                toggle.dispatchEvent(new win.MouseEvent("mousedown", { ...base, buttons: 1 }));
                                toggle.dispatchEvent(new win.MouseEvent("mouseup", { ...base, buttons: 0 }));
                                toggle.dispatchEvent(new win.MouseEvent("click", { ...base, buttons: 0 }));
                                setTimeout(() => syncYAxisToggles(gd), 80);
                                break;
                            }
                        }
                    });
                }
            });
        }

        function bindAllPlots() {
            try {
                doc.querySelectorAll(".js-plotly-plot").forEach((gd) => {
                    syncYAxisToggles(gd);
                    if (!gd.dataset.iedPlotBound && typeof gd.on === "function") {
                        gd.dataset.iedPlotBound = "1";
                        gd.on("plotly_afterplot", () => syncYAxisToggles(gd));
                        gd.on("plotly_relayout", () => setTimeout(() => syncYAxisToggles(gd), 30));
                    }
                });
            } catch (e) {}
        }

        forceLtr();
        setTimeout(forceLtr, 150);
        bindAllPlots();
        setTimeout(bindAllPlots, 250);

        if (!win.__iedDomObserver) {
            win.__iedDomObserver = new win.MutationObserver(() => bindAllPlots());
            win.__iedDomObserver.observe(doc.body, { childList: true, subtree: true });
        }
    })();
    </script>
    """,
    height=0,
    width=0,
)


# --------------------------------------------------------------------------- cached helpers
@st.cache_resource(max_entries=4, show_spinner="Loading recording…")
def _load(path: str, mtime: float, subject_id: str, recording_id: str) -> Recording:
    info = RecordingInfo(subject_id=subject_id, recording_id=recording_id, path=Path(path))
    return load_recording(info)


@st.cache_data(max_entries=16, show_spinner="Scoring expert annotations with detector…")
def _expert_candidates(
    _recording: Recording,
    rec_key: str,
    mtime: float,
    window_sec: float,
    det_bipolar: bool,
    det_line_freq: float,
) -> pd.DataFrame:
    gt = BidsEventsDisplayer(window_sec=window_sec).get_candidates(_recording)
    if gt.empty:
        return gt
    cfg = DetectorConfig(window_sec=window_sec, bipolar=det_bipolar, line_freq=det_line_freq)
    return score_events(_recording, gt, cfg=cfg)


def _get_scan_state(scan_key: tuple, start_sec: float) -> dict:
    """Per-recording incremental scan cache (persists when switching recordings or montages)."""
    states: dict = st.session_state.setdefault("scan_states", {})
    if scan_key not in states:
        states[scan_key] = {
            "start_sec": float(start_sec),
            "scanned_until": float(start_sec),
            "raw_df": empty_candidates_df(),
        }
    return states[scan_key]


def _append_chunk_results(state: dict, part: pd.DataFrame, merge_window_sec: float) -> None:
    if part.empty:
        return
    if state["raw_df"].empty:
        state["raw_df"] = part.reset_index(drop=True)
    else:
        state["raw_df"] = deduplicate_candidates(
            pd.concat([state["raw_df"], part], ignore_index=True),
            merge_window_sec=merge_window_sec,
        )


def advance_scan(
    recording: Recording,
    state: dict,
    det_cfg: DetectorConfig,
    *,
    min_step_sec: float = 30.0,
    target_min_events: int | None = None,
    max_scan_sec: float = 300.0,
) -> pd.DataFrame:
    """Scan forward in ``det_cfg.chunk_sec`` chunks until ``min_step_sec`` (and optional new event) is met."""
    start_cursor = float(state["scanned_until"])
    limit = min(float(recording.duration_sec), start_cursor + max(min_step_sec, max_scan_sec))
    min_until = min(float(recording.duration_sec), start_cursor + min_step_sec)

    while state["scanned_until"] < limit:
        t0 = float(state["scanned_until"])
        t1 = min(t0 + det_cfg.chunk_sec, float(recording.duration_sec))
        part = scan_chunk(recording, t0, t1, cfg=det_cfg)
        _append_chunk_results(state, part, det_cfg.merge_window_sec)
        state["scanned_until"] = t1

        if state["scanned_until"] >= min_until:
            if target_min_events is None:
                break
            filtered = rescore_candidates(state["raw_df"], det_cfg, apply_filters=True)
            if len(filtered) >= target_min_events:
                return filtered

    return rescore_candidates(state["raw_df"], det_cfg, apply_filters=True)


def scan_full_recording(recording: Recording, state: dict, det_cfg: DetectorConfig) -> pd.DataFrame:
    """Scan remaining recording duration with a live Streamlit progress bar."""
    rem_start = float(state["scanned_until"])
    total = max(float(recording.duration_sec) - rem_start, 1e-6)
    bar = st.progress(0.0, text=f"Scanning recording ({rem_start:.0f}s → {recording.duration_sec:.0f}s)…")
    try:
        while state["scanned_until"] < recording.duration_sec:
            t0 = float(state["scanned_until"])
            t1 = min(t0 + det_cfg.chunk_sec, float(recording.duration_sec))
            part = scan_chunk(recording, t0, t1, cfg=det_cfg)
            _append_chunk_results(state, part, det_cfg.merge_window_sec)
            state["scanned_until"] = t1
            frac = min((t1 - rem_start) / total, 1.0)
            bar.progress(frac, text=f"Scanned {t1:.0f}s / {recording.duration_sec:.0f}s…")
    finally:
        bar.empty()
    return rescore_candidates(state["raw_df"], det_cfg, apply_filters=True)


@st.cache_resource(max_entries=16, show_spinner="Loading / training Falach LightGBM model…")
def _load_falach_booster(variant: str, exclude_subject: str | None) -> tuple[object, str]:
    return get_or_train_falach_booster(
        variant,
        cache_dir=REPO_ROOT / ".cache",
        exclude_subject=exclude_subject,
    )


def _get_falach_scan_state(scan_key: tuple, start_sec: float) -> dict:
    """Per-recording incremental epoch-probability cache for Falach LightGBM models."""
    states: dict = st.session_state.setdefault("falach_scan_states", {})
    if scan_key not in states:
        states[scan_key] = {
            "start_sec": float(start_sec),
            "scanned_until": float(start_sec),
            "epoch_df": empty_falach_epoch_df(),
        }
    return states[scan_key]


def _append_falach_epochs(state: dict, part: pd.DataFrame) -> None:
    if part.empty:
        return
    if state["epoch_df"].empty:
        state["epoch_df"] = part.reset_index(drop=True)
    else:
        combined = pd.concat([state["epoch_df"], part], ignore_index=True)
        state["epoch_df"] = combined.drop_duplicates(subset=["epoch_id", "chan_name"], keep="last").reset_index(drop=True)


def _falach_candidates_from_state(
    recording: Recording,
    state: dict,
    *,
    variant: str,
    model_label: str,
    threshold: float,
    window_sec: float,
) -> pd.DataFrame:
    return falach_epochs_to_candidates(
        state["epoch_df"],
        recording_id=recording.recording_id,
        subject_id=recording.subject_id,
        threshold=threshold,
        window_sec=window_sec,
        duration_limit_sec=recording.duration_sec,
        variant_label=model_label,
        id_prefix=variant,
    )


def advance_falach_scan(
    recording: Recording,
    state: dict,
    booster: object,
    falach_cfg: FalachConfig,
    *,
    variant: str,
    model_label: str,
    threshold: float,
    window_sec: float,
    min_step_sec: float = 60.0,
    target_min_events: int | None = None,
    max_scan_sec: float = 300.0,
) -> pd.DataFrame:
    """Incrementally score Falach 250 ms epochs forward in chunks and re-filter at ``threshold``."""
    bids_cache = REPO_ROOT / ".cache" / "falach_bids_all_monopolar.parquet"
    start_cursor = float(state["scanned_until"])
    limit = min(float(recording.duration_sec), start_cursor + max(min_step_sec, max_scan_sec))
    min_until = min(float(recording.duration_sec), start_cursor + min_step_sec)
    chunk_sec = 60.0

    while state["scanned_until"] < limit:
        t0 = float(state["scanned_until"])
        t1 = min(t0 + chunk_sec, float(recording.duration_sec))
        part = score_falach_chunk(recording, t0, t1, booster, cfg=falach_cfg, bids_cache_path=bids_cache)
        _append_falach_epochs(state, part)
        state["scanned_until"] = t1

        if state["scanned_until"] >= min_until:
            if target_min_events is None:
                break
            filtered = _falach_candidates_from_state(
                recording, state, variant=variant, model_label=model_label, threshold=threshold, window_sec=window_sec
            )
            if len(filtered) >= target_min_events:
                return filtered

    return _falach_candidates_from_state(
        recording, state, variant=variant, model_label=model_label, threshold=threshold, window_sec=window_sec
    )


def scan_full_falach_recording(
    recording: Recording,
    state: dict,
    booster: object,
    falach_cfg: FalachConfig,
    *,
    variant: str,
    model_label: str,
    threshold: float,
    window_sec: float,
) -> pd.DataFrame:
    """Score the remaining recording duration with Falach LightGBM and a live progress bar."""
    bids_cache = REPO_ROOT / ".cache" / "falach_bids_all_monopolar.parquet"
    rem_start = float(state["scanned_until"])
    total = max(float(recording.duration_sec) - rem_start, 1e-6)
    chunk_sec = 60.0
    bar = st.progress(0.0, text=f"Scoring with {model_label} ({rem_start:.0f}s → {recording.duration_sec:.0f}s)…")
    try:
        while state["scanned_until"] < recording.duration_sec:
            t0 = float(state["scanned_until"])
            t1 = min(t0 + chunk_sec, float(recording.duration_sec))
            part = score_falach_chunk(recording, t0, t1, booster, cfg=falach_cfg, bids_cache_path=bids_cache)
            _append_falach_epochs(state, part)
            state["scanned_until"] = t1
            frac = min((t1 - rem_start) / total, 1.0)
            bar.progress(frac, text=f"Scored {t1:.0f}s / {recording.duration_sec:.0f}s…")
    finally:
        bar.empty()
    return _falach_candidates_from_state(
        recording, state, variant=variant, model_label=model_label, threshold=threshold, window_sec=window_sec
    )


@st.cache_resource(show_spinner="Preparing template brain (first run downloads ~30 MB of atlases)…")
def _brain_assets_cached() -> BrainAssets:
    return load_brain_assets(BRAIN_ASSET_DIR)


def brain_assets() -> BrainAssets | None:
    """Template brain + atlases, or ``None`` (error kept in session state so failures don't retry every rerun)."""
    if st.session_state.get("brain_assets_error"):
        return None
    try:
        return _brain_assets_cached()
    except Exception as exc:  # noqa: BLE001 - network / parsing errors must not break annotation
        st.session_state.brain_assets_error = f"{type(exc).__name__}: {exc}"
        return None


@st.cache_data(max_entries=16, show_spinner=False)
def _electrodes(path: str, tsv_mtime: float, atlas_ok: bool) -> pd.DataFrame | None:
    """Contacts with coordinates and atlas regions (one lookup per recording, not per rerun)."""
    df = load_electrodes(path)
    if df is None:
        return None
    if atlas_ok:
        out = assign_regions(df, _brain_assets_cached())
    else:
        out = df.assign(shaft=[shaft_of(n) for n in df["name"]], hemisphere=hemisphere_of(df["x"].to_numpy()),
                        region="Unknown (atlas unavailable)", region_dist_mm=np.nan)
    out.attrs = {**df.attrs, "cache_key": (path, tsv_mtime, atlas_ok)}
    return out


@st.cache_data(max_entries=64, show_spinner=False)
def _positions(_electrodes_df: pd.DataFrame, electrodes_key: tuple, channels: tuple[str, ...]) -> pd.DataFrame:
    return channel_positions(list(channels), _electrodes_df)


def positions_for(electrodes: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    return _positions(electrodes, electrodes.attrs["cache_key"], tuple(channels))


@st.cache_resource(max_entries=8, show_spinner=False)
def _static_brain(hemis: tuple[str, ...], subcortical: bool, opacity: float) -> list:
    assets = _brain_assets_cached()
    traces = [t for h in hemis for t in cortex_traces(assets, h, opacity)]
    return traces + (subcortical_traces(assets, opacity) if subcortical else [])


def _apply_preset(model_name: str = MODEL_V4) -> None:
    spec = MODEL_SPECS[model_name]
    threshold = spec["presets"].get(st.session_state.get(spec["preset_key"]))
    if threshold is not None:
        st.session_state[spec["slider_key"]] = threshold


def _sync_preset_from_slider(model_name: str = MODEL_V4) -> None:
    spec = MODEL_SPECS[model_name]
    cur = round(float(st.session_state.get(spec["slider_key"], spec["default_thr"])), spec["decimals"])
    matched = next(
        (name for name, threshold in spec["presets"].items() if threshold is not None and round(threshold, spec["decimals"]) == cur),
        "Custom",
    )
    st.session_state[spec["preset_key"]] = matched


def _render_preset_stats(thr: float, model_name: str = MODEL_V4) -> None:
    """Show fixed 25-subject BIDS benchmark results for the nearest measured threshold."""
    spec = MODEL_SPECS[model_name]
    stats_map = spec["stats"]
    dec = spec["decimals"]
    tol = 0.0005 if dec >= 3 else 0.005
    nearest_thr = min(stats_map, key=lambda t: abs(t - thr))
    s = stats_map[nearest_thr]
    threshold_note = "Nearest measured threshold" if abs(nearest_thr - thr) > tol else "Threshold"
    ratio_str = f"{s['tp_fp']:.2f} : 1" if s["tp_fp"] >= 1.0 else f"1 : {s['fp_tp']:.2f}"
    st.caption(
        f"BIDS benchmark · 25 subjects · 76.7 min · 853 expert events  \n"
        f"{threshold_note}: {nearest_thr:.{dec}f}. {spec['stats_note']}"
    )
    epoch_line = f"\n\n{spec['epoch_summary']}" if spec.get("epoch_summary") else ""
    st.markdown(
        f"**Recall**  \n"
        f"±0.25 s: **{100 * s['rec']:.1f}%**  \n"
        f"±0.50 s: **{100 * s['rec50']:.1f}%**  \n"
        f"Mean per subject (±0.25 s): **{100 * s['subj']:.1f}%**\n\n"
        f"**Other metrics (±0.25 s)**  \n"
        f"Precision: **{100 * s['prec']:.1f}%**  \n"
        f"F1 score: **{s['f1']:.3f}**  \n"
        f"True positives: **{s['tp_m']:.1f}/min**  \n"
        f"False positives: **{s['fp_m']:.1f}/min**  \n"
        f"True : false positives: **{ratio_str}**"
        f"{epoch_line}"
    )


def _confidence_style(score: float, model_name: str = MODEL_V4) -> tuple[str, str, str, str]:
    """Return ``(bg, border, text_color, tier_label)`` color-coded by confidence intensity."""
    s = float(score)
    tiers = MODEL_SPECS.get(model_name, MODEL_SPECS[MODEL_V4])["tiers"]
    t_mod, t_high, t_vhigh = tiers[0][0], tiers[1][0], tiers[2][0]
    if s >= t_vhigh:
        return "#fde8e8", "#dc2626", "#991b1b", "Very High"
    if s >= t_high:
        return "#ffedd5", "#ea580c", "#9a3412", "High"
    if s >= t_mod:
        return "#fef9c3", "#ca8a04", "#854d0e", "Moderate"
    return "#f1f5f9", "#64748b", "#334155", "Low"


def _tier_icon(score: float, model_name: str = MODEL_V4) -> str:
    _, _, _, tier = _confidence_style(score, model_name)
    return {"Very High": "🔴 Very High", "High": "🟠 High", "Moderate": "🟡 Moderate", "Low": "⚪ Low"}[tier]


def _style_confidence_cell(val: float, model_name: str = MODEL_V4) -> str:
    bg, border, fg, _ = _confidence_style(val, model_name)
    return f"background-color: {bg}; color: {fg}; font-weight: 700; border-left: 3px solid {border};"


def _select_overview_bar(chart_key: str, n: int) -> None:
    points = st.session_state[chart_key].selection.point_indices
    if points and 0 <= points[-1] < n:
        st.session_state.pinned_event = None
        st.session_state.idx = int(points[-1])


def _select_overview_row(table_key: str, orig_indices: tuple[int, ...]) -> None:
    rows = st.session_state[table_key].selection.rows
    if rows and 0 <= rows[0] < len(orig_indices):
        st.session_state.pinned_event = None
        st.session_state.idx = orig_indices[rows[0]]


def render_confidence_overview(
    cands: pd.DataFrame,
    current_idx: int,
    labels: dict[str, str],
    *,
    expert: bool,
    scan_incomplete: bool,
    model_name: str = MODEL_V4,
) -> None:
    """Show confidence and reviewer labels for the currently loaded candidates."""
    if cands.empty:
        with st.expander("📊 Detector Confidence Overview — 0 loaded events", expanded=True):
            st.caption("No events are available for the current source and settings.")
        return
    spec = MODEL_SPECS.get(model_name, MODEL_SPECS[MODEL_V4])
    tiers = spec["tiers"]
    dec = spec["decimals"]
    scores = cands["confidence_score"].to_numpy(dtype=np.float64)
    n = len(scores)
    med = float(np.median(scores))
    mn = float(np.min(scores))
    n_t0 = int((scores >= tiers[0][0]).sum())
    n_t1 = int((scores >= tiers[1][0]).sum())
    n_t2 = int((scores >= tiers[2][0]).sum())

    count_text = f"{n} expert events" if expert else f"{n} loaded candidates"
    with st.expander(f"📊 Detector Confidence Overview — {count_text} (median {med:.{dec}f} · min {mn:.{dec}f})", expanded=True):
        if scan_incomplete:
            st.caption("Showing candidates in the scanned range that pass the current settings; scan more to add events.")
        k = st.columns(5)
        k[0].metric("Median conf", f"{med:.{dec}f}")
        k[1].metric("Min conf", f"{mn:.{dec}f}")
        k[2].metric(f"≥ {tiers[0][1]}", f"{100 * n_t0 / n:.0f}%", f"{n_t0}/{n}", delta_color="off")
        k[3].metric(f"≥ {tiers[1][1]}", f"{100 * n_t1 / n:.0f}%", f"{n_t1}/{n}", delta_color="off")
        k[4].metric(f"≥ {tiers[2][1]}", f"{100 * n_t2 / n:.0f}%", f"{n_t2}/{n}", delta_color="off")

        # Color-coded per-event confidence bar chart
        bar_colors = [_confidence_style(s, model_name)[1] for s in scores]
        bar_line_widths = [2.5 if i == current_idx else 0.0 for i in range(n)]
        fig = go.Figure(
            go.Bar(
                x=[f"#{i + 1}" for i in range(n)],
                y=scores,
                marker=dict(color=bar_colors, line=dict(color="#0f172a", width=bar_line_widths)),
                customdata=np.column_stack(
                    [
                        cands["onset_sec"].to_numpy(),
                        [_format_channels_short(c, 4) for c in cands["channels"]],
                        cands.get("n_channels", pd.Series([0] * n)).to_numpy(),
                    ]
                ),
                hovertemplate=(
                    "<b>Event %{x}</b> (t = %{customdata[0]:.2f}s)<br>"
                    f"<b>Confidence: %{{y:.{dec}f}}</b><br>"
                    f"{'Expert' if expert else 'Candidate'} ch: %{{customdata[1]}} · "
                    "Det. ch: %{customdata[2]}<extra></extra>"
                ),
            )
        )
        for (thr, label), color in zip(tiers, ("#ca8a04", "#ea580c", "#dc2626")):
            fig.add_hline(y=thr, line_dash="dot", line_color=color, line_width=1.2)
            fig.add_annotation(
                x=1.01,
                xref="paper",
                y=thr,
                yref="y",
                text=label,
                showarrow=False,
                xanchor="left",
                font=dict(size=10, color=color),
                bgcolor="rgba(255,255,255,0.9)",
            )
        fig.update_layout(
            height=225,
            margin=dict(l=10, r=92, t=14, b=32),
            yaxis=dict(title="Confidence", range=[0.0, 1.05], showgrid=True, gridcolor="#eee"),
            xaxis=dict(title="Event #"),
            plot_bgcolor="white",
            showlegend=False,
        )
        # A fresh selection per current event lets a previously clicked bar be selected again.
        event_ids = tuple(cands["event_id"].astype(str))
        selection_context = (st.session_state.ctx, current_idx, bool(st.session_state.pinned_event), event_ids)
        chart_key = f"confidence_chart:{hash(selection_context)}"
        st.caption("Click a bar to jump to that event.")
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displaylogo": False},
            key=chart_key,
            on_select=lambda: _select_overview_bar(chart_key, n),
            selection_mode="points",
        )

        sort_mode = st.radio(
            "Table order",
            ["Lowest confidence first", "Chronological (#1 → #N)"],
            horizontal=True,
            key="confidence_overview_sort",
        )

        has_signs = (model_name == MODEL_V4 or expert) and "sign_wavelet" in cands.columns
        tbl_cols: dict[str, object] = {
            "_orig_idx": np.arange(n),
            "#": np.arange(1, n + 1),
            "Onset (s)": np.round(cands["onset_sec"].to_numpy(dtype=np.float64), 2),
            "Confidence": np.round(scores, max(dec, 2)),
            "Tier": [_tier_icon(s, model_name) for s in scores],
            "Det. ch": cands["n_channels"].to_numpy(dtype=int) if "n_channels" in cands.columns else 0,
        }
        if has_signs:
            tbl_cols.update(
                {
                    "WAV": np.round(cands["sign_wavelet"].to_numpy(dtype=np.float64), 2),
                    "TKEO": np.round(cands["sign_tkeo"].to_numpy(dtype=np.float64), 2),
                    "AMP": np.round(cands["sign_amp_slope"].to_numpy(dtype=np.float64), 2),
                    "LOGHF": np.round(cands["sign_broadband"].to_numpy(dtype=np.float64), 2),
                    "TRNS": np.round(cands["sign_transient"].to_numpy(dtype=np.float64), 2),
                }
            )
        tbl_cols.update(
            {
                "Candidate channels": ["" if expert else ", ".join(c) for c in cands["channels"]],
                "Expert channels": [", ".join(c) if expert else "" for c in cands["channels"]],
                "Expert label": cands["source_description"].fillna("").astype(str).to_numpy()
                if expert and "source_description" in cands.columns else "",
                "Your label": [labels.get(event_id, "") for event_id in event_ids],
            }
        )
        tbl = pd.DataFrame(tbl_cols)
        if sort_mode.startswith("Lowest"):
            tbl = tbl.sort_values(["Confidence", "Onset (s)"], kind="stable").reset_index(drop=True)

        orig_indices = tuple(int(i) for i in tbl["_orig_idx"])
        display_df = tbl.drop(columns=["_orig_idx"])
        fmt_map: dict[str, str] = {"Onset (s)": "{:.2f}", "Confidence": f"{{:.{dec}f}}"}
        if has_signs:
            fmt_map.update({"WAV": "{:.2f}", "TKEO": "{:.2f}", "AMP": "{:.2f}", "LOGHF": "{:.2f}", "TRNS": "{:.2f}"})
        styled = (
            display_df.style
            .map(lambda v: _style_confidence_cell(v, model_name), subset=["Confidence"])
            .format(fmt_map, na_rep="—")
        )
        st.caption("Select a row's left checkbox to jump to that event in the trace viewer.")
        table_key = f"confidence_table:{hash((selection_context, sort_mode))}"
        st.dataframe(
            styled,
            width="stretch",
            hide_index=True,
            on_select=lambda: _select_overview_row(table_key, orig_indices),
            selection_mode="single-row",
            key=table_key,
        )


def render_sticky_bar(
    info: RecordingInfo,
    ev: pd.Series,
    pos_text: str,
    current_label: str | None,
    model_name: str = MODEL_V4,
) -> None:
    """Sticky top bar showing patient (top-left) and color-coded confidence (top-right) while scrolling."""
    bg, border, fg, tier = _confidence_style(ev.confidence_score, model_name)
    dec = MODEL_SPECS.get(model_name, MODEL_SPECS[MODEL_V4])["decimals"]
    pct = int(round(np.clip(float(ev.confidence_score), 0.0, 1.0) * 100))
    lbl_text = f"{LABEL_ICONS[current_label]} {current_label}" if current_label else "⚪ Unlabelled"
    st.markdown(
        f"""
        <div class="ied-sticky-bar">
          <div class="ied-sticky-left">
            <span class="ied-patient-pill">🧠 {info.key}</span>
            <span><b>{pos_text}</b> · t = {ev.onset_sec:.3f} s</span>
          </div>
          <div class="ied-sticky-right">
            <span class="ied-conf-pill" style="background:{bg}; border-color:{border}; color:{fg};">
              Confidence {ev.confidence_score:.{dec}f} ({tier})
              <span class="ied-conf-bar"><span style="width:{pct}%; background:{border};"></span></span>
            </span>
            <span class="ied-label-pill">{lbl_text}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _select_distribution_electrode(electrodes: tuple[str, ...]) -> None:
    points = st.session_state.event_location_distribution.selection.points
    if points:
        index = points[0].get("point_index")
        if isinstance(index, int) and 0 <= index < len(electrodes):
            st.session_state.distribution_electrode = electrodes[index]


def _reset_distribution_electrode() -> None:
    st.session_state.distribution_electrode = None


def render_event_distribution(cands: pd.DataFrame, *, expert: bool, coverage: str, context: tuple) -> None:
    if st.session_state.get("distribution_context") != context:
        st.session_state.distribution_context = context
        _reset_distribution_electrode()
    with st.expander("📊 Event location distribution", expanded=False):
        source = "expert events" if expert else "proposed events"
        st.caption(
            f"{len(cands)} {source} · {coverage}. "
            "Counts include all loaded events for the current candidate settings, not just reviewed events "
            "or visible traces. Each event counts once per associated channel; multi-channel events contribute "
            "to multiple counts. Bipolar labels denote pairs, not individual-contact localization."
        )
        counts = event_location_counts(cands)
        electrode = st.session_state.get("distribution_electrode")
        if electrode is not None and electrode not in counts["electrode"].values:
            _reset_distribution_electrode()
            electrode = None
        missing = sum(not any(str(ch).strip() for ch in channels) for channels in cands["channels"])
        if missing:
            st.caption(f"{missing} events have no channel information and are not represented in the bars.")
        if counts.empty:
            st.info("No event locations available for the current candidate settings.")
            return

        def natural_key(label: str) -> tuple:
            return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", label))

        electrodes = sorted(counts["electrode"].unique(), key=natural_key)
        fig = go.Figure()
        if electrode is None:
            totals = counts.groupby("electrode")["events"].sum().reindex(electrodes)
            fig.add_bar(
                x=electrodes,
                y=totals.tolist(),
                text=totals.tolist(),
                textposition="outside",
                marker_color=TRACE_COLOR,
                hovertemplate="Electrode: %{x}<br>Event–channel associations: %{y}<br>Click to view contacts<extra></extra>",
            )
            st.caption("Click an electrode bar to explore its contacts or bipolar pairs.")
            axis_title, categories = "Electrode", electrodes
        else:
            st.button("← All electrodes", key="distribution_back", on_click=_reset_distribution_electrode)
            st.markdown(f"**Electrode {electrode} — contacts / bipolar pairs**")
            counts = counts[counts["electrode"] == electrode].copy()
            counts = counts.iloc[sorted(range(len(counts)), key=lambda i: natural_key(counts.iloc[i]["contact"]))]
            colors = []
            for contact in counts["contact"]:
                numbers = re.findall(r"\d+", contact)
                color_index = int(numbers[0]) - 1 if numbers else 0
                colors.append(qualitative.Safe[color_index % len(qualitative.Safe)])
            fig.add_bar(
                x=counts["contact"].tolist(),
                y=counts["events"].tolist(),
                text=counts["events"].tolist(),
                textposition="outside",
                customdata=counts[["channel"]].values.tolist(),
                marker_color=colors,
                hovertemplate="Channel: %{customdata[0]}<br>Events: %{y}<extra></extra>",
            )
            axis_title, categories = "Contact / bipolar pair", counts["contact"].tolist()
        fig.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=15, b=55),
            showlegend=False,
            xaxis=dict(title=axis_title, type="category", categoryorder="array", categoryarray=categories),
            yaxis=dict(title="Event–channel associations", rangemode="tozero", tickformat=",d"),
        )
        if electrode is None:
            st.plotly_chart(
                fig, width="stretch", config={"displaylogo": False}, key="event_location_distribution",
                on_select=lambda: _select_distribution_electrode(tuple(electrodes)), selection_mode="points",
            )
        else:
            st.plotly_chart(
                fig, width="stretch", config={"displaylogo": False}, key=f"event_location_contacts:{electrode}",
            )
        with st.expander("Exact location counts", expanded=False):
            st.dataframe(
                counts[["electrode", "channel", "events"]].rename(
                    columns={"electrode": "Electrode", "channel": "Channel", "events": "Events"}
                ),
                hide_index=True,
                width="stretch",
            )


# --------------------------------------------------------------------------- sidebar + top patient selector
def sidebar_data_and_patient() -> dict:
    """Foldable Data section in sidebar + Patient / Recording picker at the top of the main page."""
    sb = st.sidebar
    data_section = sb.expander("📂 Data", expanded=False)
    with data_section:
        data_dir = Path(st.text_input("Data directory", str(REPO_ROOT / "data"), key="data_directory")).expanduser()
        reviewer = st.text_input("Reviewer", getpass.getuser()).strip()
        ann_dir = Path(st.text_input("Annotations directory", str(REPO_ROOT / "outputs" / "annotations"))).expanduser()

    recordings = discover_recordings(data_dir)

    if not recordings:
        st.title("🧠 IED Annotator")
        sb.warning(f"No .parquet / .edf recordings found in `{data_dir}`.")
        if sb.button("Generate synthetic sample recording", type="primary"):
            generate_synthetic_recording(data_dir / "sub-synthetic" / "synthetic-01.parquet")
            st.rerun()
        st.info(
            "Copy a BIDS iEEG dataset (`sub-XX/ieeg/*_ieeg.edf`) or parquet recordings "
            "(`data/<subject_id>/<recording>.parquet`, wide layout with an `sfreq` metadata key or a `time` column) "
            "into the data directory, or generate a synthetic sample from the sidebar."
        )
        st.stop()

    hdr_left, hdr_right = st.columns([1.2, 2.3], vertical_alignment="bottom")
    hdr_left.title("🧠 IED Annotator")
    info = hdr_right.selectbox(
        "Patient / Recording",
        recordings,
        format_func=lambda r: r.key,
        key="recording_sel",
    )
    with sb.expander("🎯 Candidates", expanded=True):
        sources = [SOURCE_DETECTOR, SOURCE_EXPERT] if BidsEventsDisplayer.is_available(info.path) else [SOURCE_DETECTOR]
        source = st.radio("Candidate source", sources)

        det_model = MODEL_V4
        det_thr = 0.40
        det_use_mc = True
        det_bipolar = True
        det_signs = list(SIGN_NAMES)
        det_start_sec = 0.0
        det_step_sec = 60.0

        if source == SOURCE_DETECTOR:
            det_model = st.selectbox(
                "Detector model",
                list(DETECTOR_MODELS),
                index=0,
                key="det_model_sel",
                help="Choose between the unsupervised v4 multi-sign detector and the BIDS-trained Falach et al. LightGBM classifiers.",
            )
            spec = MODEL_SPECS[det_model]
            preset_key = spec["preset_key"]
            slider_key = spec["slider_key"]
            if slider_key not in st.session_state:
                st.session_state[slider_key] = spec["default_thr"]
            if preset_key not in st.session_state or st.session_state[preset_key] not in spec["presets"]:
                st.session_state[preset_key] = spec["default_preset"]

            st.selectbox(
                "Sensitivity preset",
                list(spec["presets"]),
                key=preset_key,
                on_change=_apply_preset,
                args=(det_model,),
                help="Quick presets calibrated on the 25-subject BIDS dataset; the threshold is always adjustable.",
            )
            det_thr = float(
                st.slider(
                    "Confidence threshold",
                    float(spec["min_thr"]),
                    float(spec["max_thr"]),
                    step=float(spec["step"]),
                    format=f"%.{spec['decimals']}f",
                    key=slider_key,
                    on_change=_sync_preset_from_slider,
                    args=(det_model,),
                    help="Re-filters cached scores in <20 ms without re-scanning.",
                )
            )
            if st.toggle("📊 Benchmark Stats", value=False, key=spec["stats_key"]):
                _render_preset_stats(det_thr, det_model)

            if det_model == MODEL_V4:
                det_montage = st.radio(
                    "Detector montage",
                    ["Monopolar", "Bipolar"],
                    index=1,
                    horizontal=True,
                    help="Papers 1 & 2 use monopolar; switch to Bipolar if common-mode noise is heavy.",
                )
                det_bipolar = det_montage == "Bipolar"
                show_adv = st.toggle("⚙️ Signs & scan options", value=False)
                if show_adv:
                    det_use_mc = st.toggle(
                        "Multi-channel confidence factor",
                        value=True,
                        help="Down-weights isolated 1-channel spikes and penalizes global artifacts.",
                    )
                    st.caption("Active signs (instant re-scoring):")
                    det_signs = [s for s in SIGN_NAMES if st.checkbox(SIGN_LABELS[s], value=True, key=f"sign_cb_{s}")]
                    det_start_sec = float(
                        st.number_input(
                            "Start scan at (s)",
                            min_value=0.0,
                            value=0.0,
                            step=30.0,
                            help="Offset from start of recording to begin incremental scanning.",
                        )
                    )
                    det_step_sec = float(
                        st.number_input(
                            "Scan increment (s)",
                            min_value=30.0,
                            max_value=600.0,
                            value=60.0,
                            step=30.0,
                            help="Chunk horizon scanned when advancing forward.",
                        )
                    )
                else:
                    # Preserve any user choices stored in session state when collapsed
                    det_signs = [s for s in SIGN_NAMES if st.session_state.get(f"sign_cb_{s}", True)]
            else:
                det_bipolar = False
                st.caption(
                    "Falach LightGBM scores **monopolar** 250 ms epochs (1000 Hz, 14 features from Falach et al. 2024). "
                    "BIDS subjects automatically use leak-free LOSO models."
                )
                show_scan_opts = st.toggle("⚙️ Scan options", value=False, key="falach_scan_opts")
                if show_scan_opts:
                    det_start_sec = float(
                        st.number_input(
                            "Start scan at (s)",
                            min_value=0.0,
                            value=0.0,
                            step=30.0,
                            key="falach_start_sec",
                            help="Offset from start of recording to begin incremental scoring.",
                        )
                    )
                    det_step_sec = float(
                        st.number_input(
                            "Scan increment (s)",
                            min_value=30.0,
                            max_value=600.0,
                            value=60.0,
                            step=30.0,
                            key="falach_step_sec",
                            help="Chunk horizon scored when advancing forward.",
                        )
                    )
        else:
            st.caption(
                "All expert-annotated events are shown regardless of their detector confidence. "
                "Confidence is computed live by the v4 spatially-local detector on each event's signal window."
            )
            det_montage = st.radio(
                "Detector montage (for scoring)",
                ["Monopolar", "Bipolar"],
                index=1,
                horizontal=True,
                key="expert_det_montage",
            )
            det_bipolar = det_montage == "Bipolar"
            det_use_mc = st.toggle(
                "Multi-channel confidence factor",
                value=True,
                key="expert_use_mc",
                help="Compare detector confidence on real IEDs with vs. without the multi-channel factor.",
            )
            det_signs = [s for s in SIGN_NAMES if st.session_state.get(f"sign_cb_{s}", True)]

    with sb.expander("📈 Display", expanded=False):
        with st.container(key="display_controls"):
            win = st.number_input(
                "Highlighted window (s)", 0.05, 10.0, 0.2, step=0.05,
                key="display_window",
                help="Duration of the highlighted candidate interval, centered on its detection or expert mark.",
            )
            pad = st.number_input(
                "Context padding ± (s)", 0.5, 10.0, 1.0, step=0.5, format="%.2f", key="display_padding",
            )
            gain = st.number_input(
                "Gain", 0.1, 10.0, 2.0, step=0.1, format="%.1f", key="display_gain",
                help="Amplitude multiplier of every trace.",
            )
            row_px = st.number_input(
                "Row height (px)", 12, 80, 36, step=2, key="display_row_height",
                help="Vertical space per channel; changes the plot height.",
            )

    with sb.expander("🎛️ Filters", expanded=False):
        bipolar = st.toggle(
            "Bipolar montage", value=True, key="filter_bipolar",
            help="Monopolar: single contacts as recorded. Bipolar: the file's own bipolar channels (e.g. LA1-LA2) "
            "if it has any, otherwise adjacent-contact differences computed from the monopolar contacts.",
        )
        st.caption("Bipolar" if bipolar else "Monopolar")
        use_bp = st.toggle("Bandpass", value=True, key="filter_bandpass")
        bp = None
        if use_bp:
            bp = st.slider(
                "Bandpass (Hz)", 0.1, 500.0, (1.0, 70.0), 0.1,
                key="filter_bandpass_range", persist_state="page",
            )
        use_notch = st.toggle("Notch", value=True, key="filter_notch")
        notch_freq = None
        if use_notch:
            use_60_hz = st.toggle(
                "60 Hz line frequency", value=False, key="filter_60_hz", persist_state="page",
                help="Off: 50 Hz. On: 60 Hz.",
            )
            notch_freq = 60 if use_60_hz else 50
            st.caption(f"Line frequency: {notch_freq} Hz")
        overlay_raw = st.toggle(
            "Overlay unfiltered traces",
            value=False,
            disabled=not (use_bp or use_notch),
            help="Draw the unfiltered signal in grey behind each filtered trace to see what the filters change.",
        )

    return dict(
        info=info,
        reviewer=reviewer,
        ann_dir=ann_dir,
        source=source,
        det_model=det_model,
        det_thr=det_thr,
        det_use_mc=det_use_mc,
        det_bipolar=det_bipolar,
        det_signs=tuple(det_signs),
        det_start_sec=det_start_sec,
        det_step_sec=det_step_sec,
        win=win,
        pad=pad,
        bipolar=bipolar,
        bandpass=bp,
        notch=notch_freq,
        overlay_raw=overlay_raw,
        gain=gain,
        row_px=row_px,
    )


def montage_pool(recording: Recording, bipolar: bool) -> tuple[list[str], bool]:
    """Channels offered for the montage, and whether bipolar pairs must be computed from them."""
    file_bipolar = [c for c in recording.ch_names if is_within_shaft_bipolar(c)]
    monopolar = [c for c in recording.ch_names if not is_bipolar_name(c)]
    excluded = [c for c in recording.ch_names if is_bipolar_name(c) and not is_within_shaft_bipolar(c)]
    if excluded:
        st.warning("Excluded cross-electrode bipolar channels from bipolar detection and display: " + ", ".join(excluded))
    if bipolar and file_bipolar:
        return file_bipolar, False
    if bipolar:
        return monopolar, True
    return (monopolar or recording.ch_names), bipolar


def spatial_filter(positions: pd.DataFrame | None) -> set[str] | None:
    """Hemisphere / atlas-region filter (rendered inside current sidebar container)."""
    if positions is None or positions.empty:
        st.radio("Hemisphere", list(HEMI_CHOICES), horizontal=True, disabled=True,
                 help="Spatial filters need electrode coordinates, which this recording does not have.")
        st.multiselect("Atlas regions", [], disabled=True, placeholder="No electrode coordinates")
        return None
    hemi = st.radio("Hemisphere", list(HEMI_CHOICES), horizontal=True, help=SPATIAL_HELP)
    counts = pd.Series([r for rs in positions["regions"] for r in dict.fromkeys(rs)]).value_counts()
    regions = st.multiselect(
        "Atlas regions",
        sorted(counts.index),
        placeholder="All regions",
        format_func=lambda r: f"{r} ({counts[r]})",
        help=SPATIAL_HELP,
    )
    if HEMI_CHOICES[hemi] is None and not regions:
        return None
    return set(filter_channels_spatially(positions, HEMI_CHOICES[hemi], regions))


def channel_selector(pool: list[str], compute: bool, positions: pd.DataFrame | None) -> list[str]:
    """Foldable sidebar section for shaft + spatial (intersection) + per-channel selection."""
    shafts = group_by_shaft(pool)
    with st.sidebar.expander("🔬 Channels & Spatial", expanded=False):
        chosen_shafts = st.multiselect(
            "Probes / shafts", list(shafts), default=list(shafts),
            help="Combined with the hemisphere / region filters below as an intersection.",
        )
        allowed = spatial_filter(positions)
        options = [ch for s in chosen_shafts for ch in shafts[s] if allowed is None or ch in allowed]
        label = "Contacts (bipolar pairs computed from these)" if compute else "Channels"
        selected = st.multiselect(label, options, default=options)
        st.radio(
            "Display mode",
            ["Event neighborhood", "All selected channels"],
            index=0,
            key="channel_display_mode",
            help="Neighborhood changes only what is plotted. It never changes candidate detection or annotations.",
        )
        st.number_input(
            "Adjacent contacts per side",
            min_value=0,
            max_value=20,
            value=1,
            step=1,
            key="channel_neighborhood_size",
            help="Number of neighboring contacts or bipolar derivations shown on each side.",
            disabled=st.session_state.get("channel_display_mode") == "All selected channels",
        )
        return selected


# --------------------------------------------------------------------------- signal + plot
def prepare_traces(recording: Recording, event: pd.Series, channels: list[str], compute_bipolar: bool, cfg: dict):
    """Return ``(times, filtered, unfiltered, names)`` for the event's context window.

    ``unfiltered`` is only mean-removed, for the raw overlay and the spectral summary.
    """
    tmin = event.onset_sec - cfg["pad"]
    tmax = event.onset_sec + event.duration_sec + cfg["pad"]
    margin = FILTER_MARGIN_SEC if (cfg["bandpass"] or cfg["notch"]) else 0.0
    pair_names = [ch for ch in channels if is_bipolar_name(ch)]
    if compute_bipolar and pair_names:
        pair_list: list[tuple[str, str]] = []
        seen_pairs: set[frozenset[str]] = set()
        input_names: list[str] = []
        for name in pair_names:
            parts = bipolar_parts(name)
            if parts is None:
                continue
            pair_key = frozenset(parts)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            pair_list.append(parts)
            for contact in parts:
                if contact not in input_names:
                    input_names.append(contact)
        if not pair_list:
            return np.array([]), np.empty((0, 0)), np.empty((0, 0)), []
        times, data, names = recording.get_window(tmin - margin, tmax + margin, input_names)
        idx = {name: i for i, name in enumerate(names)}
        pair_data = np.vstack([data[idx[a]] - data[idx[b]] for a, b in pair_list])
        pair_output_names = [f"{a}-{b}" for a, b in pair_list]
        data = pair_data
        names = pair_output_names
    else:
        times, data, names = recording.get_window(tmin - margin, tmax + margin, channels)
        data = data.astype(np.float64)
        if compute_bipolar:
            data, names, _ = to_bipolar(data, names)
    data = data.astype(np.float64)
    raw = data
    if data.size and cfg["bandpass"]:
        data = bandpass(data, recording.sfreq, *cfg["bandpass"])
    if data.size and cfg["notch"]:
        data = notch(data, recording.sfreq, cfg["notch"])
    keep = (times >= tmin) & (times <= tmax)
    raw = raw[:, keep]
    raw = raw - raw.mean(axis=1, keepdims=True) if raw.size else raw
    return times[keep], data[:, keep], raw, names


def is_event_trace(name: str, event_channels: set[str]) -> bool:
    """Exact match, or a bipolar derivation with at least one contact in ``event_channels``."""
    if name in event_channels:
        return True
    parts = bipolar_parts(name)
    return parts is not None and any(p in event_channels for p in parts)


def _get_channel_scores(event: pd.Series) -> dict[str, float]:
    """Return ``{channel: score}`` from an event row if present and valid."""
    val = event.get("channel_scores", None) if hasattr(event, "get") else None
    if isinstance(val, dict) and val:
        return {str(k): float(v) for k, v in val.items() if v is not None}
    return {}


def _channel_intensity_style(
    name: str,
    event_channels: set[str],
    channel_scores: dict[str, float],
) -> tuple[str, float, float | None, str | None, str, str, str]:
    """Return ``(line_color, line_width, score, tier, pill_bg, pill_border, pill_fg)`` for a trace."""
    if not is_event_trace(name, event_channels):
        return TRACE_COLOR, 0.9, None, None, "#f1f5f9", "#cbd5e1", "#334155"
    if not channel_scores:
        return EVENT_COLOR, 1.4, None, "Event", "#fef2f2", "#fecaca", "#991b1b"

    if name in channel_scores:
        sc = float(channel_scores[name])
    else:
        parts = bipolar_parts(name)
        sc = max((float(channel_scores[p]) for p in (parts or ()) if p in channel_scores), default=0.0)
    s_max = max(channel_scores.values()) if channel_scores else 1.0
    rel = sc / max(s_max, 1e-6)
    if rel >= 0.85:
        return "#b91c1c", 2.1, sc, "Primary", "#fee2e2", "#dc2626", "#7f1d1d"
    if rel >= 0.68:
        return "#ea580c", 1.5, sc, "Strong", "#ffedd5", "#f97316", "#9a3412"
    return "#d97706", 1.15, sc, "Mild", "#fef3c7", "#f59e0b", "#92400e"


def build_figure(times, data, raw, names, event: pd.Series, cfg: dict) -> go.Figure:
    offset_step = TRACE_SPACING_STD * robust_scale(data)
    event_channels = set(event.channels)
    channel_scores = _get_channel_scores(event)
    offsets = -np.arange(len(names)) * offset_step
    overlay = cfg["overlay_raw"] and (cfg["bandpass"] or cfg["notch"])
    fig = go.Figure()
    tick_labels: list[str] = []
    for name, trace, raw_trace, off in zip(names, data, raw, offsets):
        col, width, ch_sc, tier, *_ = _channel_intensity_style(name, event_channels, channel_scores)
        if tier is None:
            tick_labels.append(name)
        elif tier in ("Primary", "Strong", "Event"):
            tick_labels.append(f"<span style='color:{col}'><b>{name}</b></span>")
        else:
            tick_labels.append(f"<span style='color:{col}'>{name}</span>")
        if overlay:
            fig.add_trace(
                go.Scattergl(
                    x=times,
                    y=off + cfg["gain"] * raw_trace,
                    customdata=raw_trace,
                    name=name,
                    legendgroup=name,
                    showlegend=False,
                    mode="lines",
                    line=dict(width=0.8, color=RAW_OVERLAY_COLOR),
                    hovertemplate="<b>%{fullData.name} (unfiltered)</b><br>t = %{x:.4f} s<br>"
                    "amp = %{customdata:.2f}<extra></extra>",
                )
            )
        score_note = f"<br>channel score = {ch_sc:.2f} ({tier})" if ch_sc is not None and tier else ""
        fig.add_trace(
            go.Scattergl(
                x=times,
                y=off + cfg["gain"] * trace,
                customdata=trace,
                name=name,
                legendgroup=name,
                mode="lines",
                line=dict(width=width, color=col),
                hovertemplate=(
                    "<b>%{fullData.name}</b>"
                    + score_note
                    + "<br>t = %{x:.4f} s<br>amp = %{customdata:.2f}<extra></extra>"
                ),
            )
        )
    fig.add_vrect(
        x0=event.onset_sec,
        x1=event.onset_sec + event.duration_sec,
        fillcolor="orange",
        opacity=0.25,
        line_width=0,
        layer="below",
    )
    fig.update_layout(
        height=max(300, cfg["row_px"] * len(names) + 120),
        margin=dict(l=10, r=10, t=30, b=40),
        uirevision=str(event.event_id),
        hovermode="closest",
        plot_bgcolor="white",
        # Keep Plotly's legend mounted inside the plot area (hidden via JS) so clicking left y-axis
        # channel names triggers Plotly's native trace toggle while giving traces full horizontal width.
        legend=dict(x=1.0, xanchor="right", y=1.0, bgcolor="rgba(0,0,0,0)", itemsizing="constant"),
        dragmode="zoom",
        xaxis=dict(
            title="Time (s)", showgrid=True, gridcolor="#eee", zeroline=False,
            range=[event.onset_sec - cfg["pad"], event.onset_sec + event.duration_sec + cfg["pad"]],
            autorange=False,
            uirevision=f"{event.event_id}:{cfg['pad']}:{st.session_state.get('trace_zoom_revision', 0)}",
        ),
        yaxis=dict(
            fixedrange=True,
            tickvals=offsets,
            ticktext=tick_labels,
            tickfont=dict(size=16),
            # Explicit y-range keeps topmost/bottommost channel labels visible (and traces stationary)
            # when toggled off via clicking the left y-axis.
            range=[float(offsets[-1] - 0.85 * offset_step), float(offsets[0] + 0.85 * offset_step)]
            if len(offsets)
            else None,
            showgrid=False,
            zeroline=False,
        ),
    )
    return fig


def plot_caption(sfreq: float, raw: np.ndarray, cfg: dict, compute_bipolar: bool, has_intensity: bool = False) -> str:
    """Legend for colours/montage plus how much the display filters can change this window."""
    montage = (
        "computed adjacent-contact bipolar" if compute_bipolar
        else "bipolar channels stored in the file" if cfg["bipolar"]
        else "monopolar contacts"
    )
    if has_intensity:
        color_legend = (
            ":red[**Deep red (thick)**] = primary peak channel · "
            ":orange[**orange**] = strong secondary · **amber** = mild local co-activation"
        )
    else:
        color_legend = ":red[**Red**] = channels listed for this candidate (bipolar traces are red if either contact is listed)"
    text = (
        f"{color_legend}; "
        ":orange[orange band] = candidate window · **Click any channel name on the left y-axis to toggle it on/off.** "
        f"Montage: {montage}."
    )
    l_freq, h_freq = cfg["bandpass"] or (1.0, 70.0)
    line = cfg["notch"] or 50
    s = spectral_summary(raw, sfreq, line, l_freq, h_freq)
    if np.isfinite(s["line_ratio"]):
        noise = "none - notch has no visible effect" if s["line_ratio"] < 2 else f"{s['line_ratio']:.0f}× background"
        text += (
            f"  \nUnfiltered window: {line} Hz line noise: {noise} · power < {l_freq:g} Hz: "
            f"{100 * s['frac_below_l']:.0f}% · power > {h_freq:g} Hz: {100 * s['frac_above_h']:.1f}% "
            "(small percentages mean the corresponding filter edge barely changes the traces)."
        )
    return text


def render_traces(recording: Recording, ev: pd.Series, channels: list[str], compute_bipolar: bool, cfg: dict) -> None:
    if not channels:
        st.warning("Select at least one channel in the sidebar.")
        return
    times, data, raw, names = prepare_traces(recording, ev, channels, compute_bipolar, cfg)
    if not names:
        st.warning("No bipolar pairs can be formed from the selected channels.")
        return
    with st.container(key="trace_viewer"):
        st.plotly_chart(
            build_figure(times, data, raw, names, ev, cfg),
            width="stretch",
            key="trace_plot",
            config={
                "scrollZoom": True, "displaylogo": False,
                "modeBarButtonsToRemove": ["autoScale2d", "pan2d", "select2d", "lasso2d"],
            },
        )
    trace_zoom_bridge(
        context=f"{recording.info.path}:{ev.event_id}",
        onset=float(ev.onset_sec), duration=float(ev.duration_sec), padding=cfg["pad"],
    )
    st.caption(
        "Touchpad/scroll or drag to zoom in time: adjusts context padding around the event (±0.5–10 s). "
        "Home (Reset axes) or double-click resets padding to ±1 s. Gain and row height stay unchanged."
    )
    st.caption(plot_caption(recording.sfreq, raw, cfg, compute_bipolar, has_intensity=bool(_get_channel_scores(ev))))


def displayed_names(channels: list[str], compute_bipolar: bool) -> list[str]:
    """Trace names the viewer shows for ``channels`` (same rule as ``prepare_traces``)."""
    if compute_bipolar:
        if channels and all(is_bipolar_name(ch) for ch in channels):
            return list(channels)
        return [f"{a}-{b}" for a, b in bipolar_pairs(channels)]
    return list(channels)


def render_brain(info: RecordingInfo, electrodes: pd.DataFrame | None, pool: list[str], channels: list[str],
                 compute_bipolar: bool, ev: pd.Series) -> None:
    """3D template brain with the recording's contacts (when coordinates exist)."""
    if brain_assets() is None:
        st.warning(f"3D brain unavailable (could not fetch / build template assets): "
                   f"{st.session_state.brain_assets_error}. Traces and labelling keep working.")
        if st.button("Retry loading the 3D brain"):
            del st.session_state["brain_assets_error"]
            st.rerun()
        return
    c = st.columns([1, 1, 1.4, 2])
    hemis = tuple(h for h, on in (("L", c[0].toggle("Left cortex", True, key="brain_lh")),
                                   ("R", c[1].toggle("Right cortex", True, key="brain_rh"))) if on)
    sub = c[2].toggle("Hippocampus & amygdala", True, key="brain_sub")
    opacity = c[3].slider("Cortex opacity", 0.05, 1.0, 0.15, 0.05, key="brain_opacity")
    static = _static_brain(hemis, sub, opacity)

    elec, missing = [], []
    if electrodes is None:
        st.info("This recording has no electrode coordinates (no BIDS `*_electrodes.tsv` or sidecar), so the 3D "
                "view shows the labelled template brain only and is not linked to channel filtering.")
    else:
        names = displayed_names(pool, compute_bipolar)
        positions = positions_for(electrodes, names)
        missing = [n for n in names if n not in set(positions["channel"])]
        visible = set(displayed_names(channels, compute_bipolar))
        elec = electrode_traces(positions, electrodes, visible, set(ev.channels), is_event_trace)
    st.plotly_chart(brain_figure(static, elec, uirevision=info.key), width="stretch",
                    config={"displaylogo": False}, key="brain3d")

    text = f"Cortex: Destrieux regions on the {TEMPLATE_NOTE}. Hover for region names; legend items toggle regions."
    if electrodes is not None:
        system = electrodes.attrs.get("coordinate_system", "unknown")
        text = (
            f":red[**Red**, labelled] = channels listed for this candidate · opaque = shown in the trace viewer · "
            f"faded = filtered out (faded red = candidate channel filtered out). Bipolar channels sit at the "
            f"midpoint of their contacts. Contacts: `{system}` "
            "coordinates, regions from Harvard-Oxford (MNI152).  \n" + text
        )
        if "MNI" not in system.upper():
            st.warning(f"Electrode coordinate system is `{system}`, not MNI: positions and regions may be wrong.")
    if missing:
        text += f"  \nNo coordinates for (not drawn): {', '.join(missing)}."
    st.caption(text)


# --------------------------------------------------------------------------- state / callbacks
def labelled_ids(store: AnnotationStore, reviewer: str) -> dict[str, str]:
    df = store.for_reviewer(reviewer)
    return dict(zip(df["event_id"], df["label"]))


def next_unlabelled(cands: pd.DataFrame, done: dict[str, str], start: int) -> int | None:
    n = len(cands)
    for step in range(1, n + 1):
        i = (start + step) % n
        if cands.event_id.iloc[i] not in done:
            return i
    return None


def go_to(delta: int, n: int, can_scan_more: bool = False) -> None:
    st.session_state.pinned_event = None
    target = st.session_state.idx + delta
    if delta > 0 and target >= n and can_scan_more:
        st.session_state.need_scan_more = True
        st.session_state.idx = n  # will land on first newly discovered suspect
        return
    st.session_state.idx = int(np.clip(target, 0, max(n - 1, 0)))


def apply_label(
    label: str,
    store: AnnotationStore,
    cands: pd.DataFrame,
    ev_dict: dict,
    reviewer: str,
    can_scan_more: bool = False,
) -> None:
    store.annotate(
        event_id=ev_dict["event_id"],
        subject_id=ev_dict["subject_id"],
        onset_sec=ev_dict["onset_sec"],
        duration_sec=ev_dict["duration_sec"],
        channels=ev_dict["channels"],
        label=label,
        reviewer=reviewer,
        notes=st.session_state.get(f"notes_{ev_dict['event_id']}", ""),
    )
    st.session_state.pinned_event = None
    if cands.empty:
        return
    nxt = next_unlabelled(cands, labelled_ids(store, reviewer), st.session_state.idx)
    if nxt is None:
        if can_scan_more:
            st.session_state.need_scan_more = True
            st.session_state.idx = len(cands)
        else:
            st.session_state.flash = "🎉 All candidate events have been reviewed."
            go_to(1, len(cands))
    else:
        st.session_state.idx = nxt


def clear_label(store: AnnotationStore, event_id: str, reviewer: str) -> None:
    store.remove(event_id, reviewer)


def _on_jump(cands: pd.DataFrame, extra_by_id: dict[str, dict]) -> None:
    eid = st.session_state.get("jump_sel_id")
    if not eid:
        return
    matches = cands.index[cands.event_id == eid].tolist() if not cands.empty else []
    if matches:
        st.session_state.idx = int(matches[0])
        st.session_state.pinned_event = None
    elif eid in extra_by_id:
        st.session_state.pinned_event = extra_by_id[eid]


def _parse_channels_field(val) -> list[str]:
    if isinstance(val, (list, tuple)):
        return [str(c) for c in val if str(c).strip()]
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    return [c.strip() for c in str(val).split(",") if c.strip()]


def _record_visited(rec_key: str, ev: pd.Series) -> None:
    visited_all: dict = st.session_state.setdefault("visited_events", {})
    rec_hist: dict[str, dict] = visited_all.setdefault(rec_key, {})
    rec_hist[str(ev.event_id)] = {
        "event_id": str(ev.event_id),
        "subject_id": str(ev.subject_id),
        "onset_sec": float(ev.onset_sec),
        "duration_sec": float(ev.duration_sec),
        "channels": list(ev.channels),
        "channel_scores": _get_channel_scores(ev),
        "confidence_score": float(ev.confidence_score),
        "description": str(ev.get("description", "")),
    }


def _build_jump_catalog(
    cands: pd.DataFrame,
    store: AnnotationStore,
    reviewer: str,
    rec_key: str,
) -> tuple[list[str], dict[str, dict], dict[str, str]]:
    """Build jumpable event list combining active candidates + previously saved/visited events."""
    active_ids = set(cands.event_id.tolist()) if not cands.empty else set()
    extra_by_id: dict[str, dict] = {}
    origin_tag: dict[str, str] = {}

    # 1. Previously visited events in this session (even if later filtered out by a stricter threshold)
    for eid, item in st.session_state.get("visited_events", {}).get(rec_key, {}).items():
        if eid not in active_ids:
            extra_by_id[eid] = item
            origin_tag[eid] = "visited"

    # 2. Previously saved annotations on disk for this recording & reviewer
    rev_df = store.for_reviewer(reviewer)
    for _, r in rev_df.iterrows():
        eid = str(r["event_id"])
        if eid not in active_ids:
            prev_item = extra_by_id.get(eid)
            extra_by_id[eid] = {
                "event_id": eid,
                "subject_id": str(r["subject_id"]),
                "onset_sec": float(r["onset_sec"]),
                "duration_sec": float(r["duration_sec"]),
                "channels": _parse_channels_field(r["channels"]),
                "confidence_score": float(prev_item["confidence_score"]) if prev_item else 1.0,
                "description": (prev_item["description"] if prev_item else "Saved annotation"),
            }
            origin_tag[eid] = "saved"

    entries: list[tuple[float, str, dict, str]] = []
    for i, r in cands.iterrows():
        eid = str(r["event_id"])
        entries.append((float(r["onset_sec"]), eid, r.to_dict(), f"#{i + 1}"))
    for eid, item in extra_by_id.items():
        tag = "📌 saved" if origin_tag.get(eid) == "saved" else "🕘 visited"
        entries.append((float(item["onset_sec"]), eid, item, tag))

    entries.sort(key=lambda x: x[0])
    done = labelled_ids(store, reviewer)
    option_ids: list[str] = []
    labels: dict[str, str] = {}
    for onset, eid, item, prefix in entries:
        option_ids.append(eid)
        lbl = done.get(eid)
        icon = LABEL_ICONS.get(lbl, "⚪")
        lbl_str = lbl if lbl else "unlabelled"
        conf_str = f"conf={float(item['confidence_score']):.2f}"
        labels[eid] = (
            f"{prefix}  t={onset:.2f}s  {conf_str}  "
            f"[{_format_channels_short(item['channels'], 4)}]  {icon} {lbl_str}"
        )
    return option_ids, extra_by_id, labels


def _channels_pills_html(
    channels: list[str],
    channel_scores: dict[str, float] | None = None,
    limit: int = 6,
) -> str:
    if not channels:
        return "<span style='color:#64748b; font-size:0.85rem;'>—</span>"
    scores = channel_scores or {}
    ev_set = set(channels)
    shown = channels[:limit]
    pill_parts: list[str] = []
    for c in shown:
        _, _, sc, tier, bg, border, fg = _channel_intensity_style(c, ev_set, scores)
        sc_txt = f" <span style='opacity:0.78; font-weight:500;'>{sc:.2f}</span>" if sc is not None else ""
        title_attr = f" title='{tier} ({sc:.2f})'" if sc is not None and tier else ""
        pill_parts.append(
            f"<span{title_attr} style='display:inline-block; background:{bg}; color:{fg}; border:1px solid {border}; "
            f"border-radius:5px; padding:1px 6px; margin:2px 3px 2px 0; font-size:0.76rem; font-weight:600;'>"
            f"{c}{sc_txt}</span>"
        )
    pills = "".join(pill_parts)
    if len(channels) > limit:
        pills += (
            f"<span style='display:inline-block; background:#f1f5f9; color:#475569; border:1px solid #cbd5e1; "
            f"border-radius:5px; padding:1px 6px; margin:2px 0; font-size:0.74rem; font-weight:600;'>"
            f"+{len(channels) - limit}</span>"
        )
    return (
        f"<div style='font-size:0.82rem; color:#475569; margin-bottom:2px;'>Channels ({len(channels)})</div>"
        f"<div style='display:flex; flex-wrap:wrap; align-items:center; line-height:1.2;'>{pills}</div>"
    )


def _format_channels_short(channels: list[str], limit: int = 5) -> str:
    if not channels:
        return "—"
    if len(channels) <= limit:
        return ", ".join(channels)
    return ", ".join(channels[:limit]) + f" (+{len(channels) - limit})"


# --------------------------------------------------------------------------- main
def main() -> None:
    cfg = sidebar_data_and_patient()
    info: RecordingInfo = cfg["info"]
    mtime = info.path.stat().st_mtime

    try:
        recording = _load(str(info.path), mtime, info.subject_id, info.recording_id)
    except Exception as exc:  # noqa: BLE001 - surface any loader error in the UI
        st.error(f"Failed to load `{info.path}`: {exc}")
        st.stop()
    pool, compute_bipolar = montage_pool(recording, cfg["bipolar"])
    tsv = find_electrodes_file(info.path)
    electrodes = _electrodes(str(info.path), tsv.stat().st_mtime, brain_assets() is not None) if tsv else None
    positions = None if electrodes is None else positions_for(electrodes, pool)
    channels = channel_selector(pool, compute_bipolar, positions)

    if not cfg["reviewer"]:
        st.warning("Enter a reviewer name under **📂 Data** in the sidebar to start annotating.")
        st.stop()

    store_key = (str(cfg["ann_dir"]), recording.subject_id, recording.recording_id)
    if st.session_state.get("store_key") != store_key:
        st.session_state.store = AnnotationStore(recording.subject_id, recording.recording_id, cfg["ann_dir"])
        st.session_state.store_key = store_key
        st.session_state.pinned_event = None
    store: AnnotationStore = st.session_state.store
    reviewer = cfg["reviewer"]
    done = labelled_ids(store, reviewer)

    # ---- candidate generation (incremental chunked detector or BIDS expert annotations)
    scan_state: dict | None = None
    det_cfg: DetectorConfig | None = None
    falach_ctx: dict | None = None
    can_scan_more = False
    active_model = MODEL_V4 if cfg["source"] == SOURCE_EXPERT else cfg["det_model"]
    scope_note = ""

    det_line = float(recording.line_freq) if recording.line_freq is not None else float(cfg["notch"] or 50.0)
    if cfg["source"] == SOURCE_EXPERT:
        raw_expert = _expert_candidates(recording, info.key, mtime, cfg["win"], cfg["det_bipolar"], det_line)
        det_cfg = DetectorConfig(
            window_sec=cfg["win"],
            bipolar=cfg["det_bipolar"],
            line_freq=det_line,
            use_multichannel_factor=cfg["det_use_mc"],
            active_signs=cfg["det_signs"] or SIGN_NAMES,
        )
        # Never filter out expert events by confidence_threshold or min_channels; only compute live scores.
        cands = rescore_candidates(raw_expert, det_cfg, apply_filters=False, preserve_event_bounds=True)
    elif active_model in FALACH_MODEL_TO_VARIANT:
        variant = FALACH_MODEL_TO_VARIANT[active_model]
        try:
            booster, scope_note = _load_falach_booster(variant, recording.subject_id)
        except Exception as exc:  # noqa: BLE001 - surface missing cache or model load errors gracefully
            st.error(f"Could not load {active_model}: {exc}")
            st.stop()

        need_filter = abs(float(recording.sfreq) - 1000.0) > 1e-3
        falach_cfg = FalachConfig(apply_filters=need_filter, line_freq=det_line)
        start_sec = min(cfg["det_start_sec"], max(recording.duration_sec - 1.0, 0.0))
        scan_key = (str(info.path), mtime, variant, det_line, start_sec)
        scan_state = _get_falach_scan_state(scan_key, start_sec)
        falach_ctx = dict(
            booster=booster,
            falach_cfg=falach_cfg,
            variant=variant,
            model_label=active_model,
            threshold=cfg["det_thr"],
            window_sec=cfg["win"],
        )

        action = st.session_state.pop("scan_action", None)
        need_more = st.session_state.pop("need_scan_more", False)

        if action == "full":
            cands = scan_full_falach_recording(recording, scan_state, **falach_ctx)
        elif action == "step":
            with st.spinner(f"Scoring next chunk with {active_model}…"):
                cands = advance_falach_scan(recording, scan_state, min_step_sec=cfg["det_step_sec"], **falach_ctx)
        elif action == "step5":
            with st.spinner(f"Scoring next 5 minutes with {active_model}…"):
                cands = advance_falach_scan(recording, scan_state, min_step_sec=300.0, **falach_ctx)
        elif scan_state["scanned_until"] <= start_sec:
            # Short recordings (<= 5 min, e.g. all BIDS files) score in one fast pass; long recordings scan incrementally.
            init_step = (
                recording.duration_sec - start_sec
                if (recording.duration_sec - start_sec) <= 300.0
                else min(cfg["det_step_sec"], recording.duration_sec - start_sec)
            )
            with st.spinner(f"Scoring with {active_model}…"):
                cands = advance_falach_scan(
                    recording,
                    scan_state,
                    min_step_sec=init_step,
                    target_min_events=1,
                    max_scan_sec=300.0,
                    **falach_ctx,
                )
        elif need_more and scan_state["scanned_until"] < recording.duration_sec:
            prev_n = len(
                _falach_candidates_from_state(
                    recording, scan_state, variant=variant, model_label=active_model,
                    threshold=cfg["det_thr"], window_sec=cfg["win"],
                )
            )
            with st.spinner(f"Scoring forward with {active_model}…"):
                cands = advance_falach_scan(
                    recording,
                    scan_state,
                    min_step_sec=cfg["det_step_sec"],
                    target_min_events=prev_n + 1,
                    max_scan_sec=300.0,
                    **falach_ctx,
                )
            if len(cands) == prev_n:
                st.session_state.flash = (
                    f"No new suspects above threshold up to {scan_state['scanned_until']:.0f}s "
                    "(click Scan further or lower the threshold)."
                )
        else:
            cands = _falach_candidates_from_state(
                recording, scan_state, variant=variant, model_label=active_model,
                threshold=cfg["det_thr"], window_sec=cfg["win"],
            )

        can_scan_more = scan_state["scanned_until"] < recording.duration_sec - 1e-3
    else:
        if not cfg["det_signs"]:
            st.warning("Enable at least one sign under **🎯 Candidates → ⚙️ Signs & scan options**.")
            st.stop()
        det_cfg = DetectorConfig(
            floor_score=0.20,
            window_sec=cfg["win"],
            bipolar=cfg["det_bipolar"],
            line_freq=det_line,
            use_multichannel_factor=cfg["det_use_mc"],
            active_signs=cfg["det_signs"],
            confidence_threshold=cfg["det_thr"],
        )
        start_sec = min(cfg["det_start_sec"], max(recording.duration_sec - 1.0, 0.0))
        scan_key = (str(info.path), mtime, cfg["det_bipolar"], det_line, start_sec)
        scan_state = _get_scan_state(scan_key, start_sec)

        # Handle explicit scan buttons queued from the previous rerun or auto-scan triggers
        action = st.session_state.pop("scan_action", None)
        need_more = st.session_state.pop("need_scan_more", False)

        if action == "full":
            cands = scan_full_recording(recording, scan_state, det_cfg)
        elif action == "step":
            with st.spinner("Scanning next chunk…"):
                cands = advance_scan(recording, scan_state, det_cfg, min_step_sec=cfg["det_step_sec"])
        elif action == "step5":
            with st.spinner("Scanning next 5 minutes…"):
                cands = advance_scan(recording, scan_state, det_cfg, min_step_sec=300.0)
        elif scan_state["scanned_until"] <= start_sec:
            with st.spinner("Scanning for suspected IEDs…"):
                cands = advance_scan(
                    recording,
                    scan_state,
                    det_cfg,
                    min_step_sec=min(cfg["det_step_sec"], recording.duration_sec - start_sec),
                    target_min_events=1,
                    max_scan_sec=300.0,
                )
        elif need_more and scan_state["scanned_until"] < recording.duration_sec:
            prev_n = len(rescore_candidates(scan_state["raw_df"], det_cfg, apply_filters=True))
            with st.spinner("Scanning forward for the next suspected IED…"):
                cands = advance_scan(
                    recording,
                    scan_state,
                    det_cfg,
                    min_step_sec=cfg["det_step_sec"],
                    target_min_events=prev_n + 1,
                    max_scan_sec=300.0,
                )
            if len(cands) == prev_n:
                st.session_state.flash = (
                    f"No new suspects above threshold up to {scan_state['scanned_until']:.0f}s "
                    "(click Scan further or lower the threshold)."
                )
        else:
            cands = rescore_candidates(scan_state["raw_df"], det_cfg, apply_filters=True)

        can_scan_more = scan_state["scanned_until"] < recording.duration_sec - 1e-3

    # ---- reconcile current event when detector settings / preset change (before rendering header)
    ctx = (store_key, reviewer, cfg["source"], active_model)
    filter_sig = (
        active_model,
        cfg["det_thr"],
        cfg["det_use_mc"],
        cfg["det_signs"],
        cfg["det_bipolar"],
        cfg["win"],
    )
    prev_eid = st.session_state.get("current_event_id")
    prev_onset = st.session_state.get("current_onset_sec")

    if st.session_state.get("ctx") != ctx:
        st.session_state.ctx = ctx
        st.session_state.filter_sig = filter_sig
        st.session_state.pinned_event = None
        first = next_unlabelled(cands, done, -1) if not cands.empty else None
        st.session_state.idx = first if first is not None else 0
    elif st.session_state.get("filter_sig") != filter_sig:
        # Detector settings / preset changed: stay on current event if still valid, else find the
        # next valid event after its timestamp (scanning forward automatically if needed).
        st.session_state.filter_sig = filter_sig
        st.session_state.pinned_event = None
        matches = cands.index[cands.event_id == prev_eid].tolist() if (prev_eid is not None and not cands.empty) else []
        if matches:
            st.session_state.idx = int(matches[0])
        else:
            anchor = float(prev_onset) if prev_onset is not None else 0.0
            after = cands.index[cands.onset_sec >= anchor].tolist() if not cands.empty else []
            if not after and scan_state is not None and can_scan_more and (det_cfg is not None or falach_ctx is not None):
                auto_limit = min(recording.duration_sec, float(scan_state["scanned_until"]) + 300.0)
                with st.spinner("Current event filtered out — scanning forward for next valid suspect…"):
                    while scan_state["scanned_until"] < auto_limit:
                        if det_cfg is not None:
                            cands = advance_scan(
                                recording,
                                scan_state,
                                det_cfg,
                                min_step_sec=cfg["det_step_sec"],
                                max_scan_sec=cfg["det_step_sec"],
                            )
                        else:
                            cands = advance_falach_scan(
                                recording,
                                scan_state,
                                min_step_sec=cfg["det_step_sec"],
                                max_scan_sec=cfg["det_step_sec"],
                                **falach_ctx,
                            )
                        after = cands.index[cands.onset_sec >= anchor].tolist() if not cands.empty else []
                        if after:
                            break
                    can_scan_more = scan_state["scanned_until"] < recording.duration_sec - 1e-3
            if after:
                st.session_state.idx = int(after[0])
            elif not cands.empty:
                st.session_state.idx = len(cands) - 1
            else:
                st.session_state.idx = 0

    # ---- recording metadata & flash messages
    st.caption(
        f"**{info.key}** · {len(recording.ch_names)} channels · {recording.sfreq:g} Hz · "
        f"{recording.duration_sec:.1f} s · annotations → `{store.path}`"
    )
    if msg := st.session_state.pop("flash", None):
        st.success(msg)

    # ---- detector scan horizon bar
    if scan_state is not None:
        sc = st.columns([3.2, 1.1, 1.1, 1.3])
        scanned_pct = 100.0 * scan_state["scanned_until"] / max(recording.duration_sec, 1e-6)
        if falach_ctx is not None:
            cache_detail = f"{len(scan_state['epoch_df']):,} ch-epochs scored · {scope_note}"
        else:
            cache_detail = f"{len(scan_state['raw_df'])} raw peaks cached"
        sc[0].info(
            f"Scanned **{scan_state['start_sec']:.0f}s – {scan_state['scanned_until']:.0f}s** / "
            f"{recording.duration_sec:.0f}s ({scanned_pct:.0f}%) · "
            f"**{len(cands)}** suspects shown ({cache_detail})"
        )
        if sc[1].button(f"⏩ +{int(cfg['det_step_sec'])}s", disabled=not can_scan_more, width="stretch"):
            st.session_state.scan_action = "step"
            st.rerun()
        if sc[2].button("⏩ +5 min", disabled=not can_scan_more, width="stretch"):
            st.session_state.scan_action = "step5"
            st.rerun()
        if sc[3].button("🔍 Scan full", disabled=not can_scan_more, width="stretch"):
            st.session_state.scan_action = "full"
            st.rerun()

    coverage = (
        f"scanned {scan_state['start_sec']:g}–{scan_state['scanned_until']:g} s"
        if scan_state is not None else "all loaded expert annotations"
    )
    render_event_distribution(
        cands, expert=cfg["source"] == SOURCE_EXPERT, coverage=coverage,
        context=(str(info.path), mtime, cfg["source"], active_model, cfg["det_bipolar"], cfg["det_start_sec"]),
    )

    n = len(cands)
    pinned = st.session_state.get("pinned_event")
    if n == 0 and pinned is None:
        if can_scan_more:
            st.info(
                "No suspected IEDs passed the current threshold in the scanned range so far. "
                "Lower the **Confidence threshold** or click **⏩ Scan** above."
            )
        else:
            st.info("This recording has no candidate events for the selected source and thresholds.")
        render_confidence_overview(
            cands, -1, done, expert=cfg["source"] == SOURCE_EXPERT, scan_incomplete=can_scan_more, model_name=active_model
        )
        st.stop()

    if pinned is not None:
        ev = pd.Series(pinned)
        idx = int(np.clip(st.session_state.get("idx", 0), 0, max(n - 1, 0)))
        pos_text = "📌 Saved / Visited"
    else:
        st.session_state.idx = int(np.clip(st.session_state.get("idx", 0), 0, n - 1))
        idx = st.session_state.idx
        ev = cands.iloc[idx]
        pos_text = f"Event {idx + 1} / {n}" + ("+" if can_scan_more else "")

    st.session_state.current_event_id = str(ev.event_id)
    st.session_state.current_onset_sec = float(ev.onset_sec)
    _record_visited(info.key, ev)

    current = done.get(str(ev.event_id))

    # ---- sticky patient (top-left) + color-coded confidence (top-right) bar
    render_sticky_bar(info, ev, pos_text, current, model_name=active_model)

    if n > 0:
        reviewed = sum(eid in done for eid in cands.event_id)
        st.progress(reviewed / n, text=f"Reviewed {reviewed} / {n} loaded events")

    bg, border, fg, tier = _confidence_style(ev.confidence_score, active_model)
    conf_dec = MODEL_SPECS.get(active_model, MODEL_SPECS[MODEL_V4])["decimals"]
    m = st.columns([0.9, 0.9, 0.9, 2.0, 1.25, 1.0])
    m[0].metric("Event", pos_text.replace("Event ", ""))
    m[1].metric("Onset (s)", f"{ev.onset_sec:.3f}")
    m[2].metric("Duration (s)", f"{ev.duration_sec:.3f}")
    m[3].markdown(_channels_pills_html(ev.channels, _get_channel_scores(ev)), unsafe_allow_html=True)
    m[4].markdown(
        f"<div style='font-size:0.82rem; color:#475569; margin-bottom:2px;'>Confidence</div>"
        f"<div style='display:inline-block; background:{bg}; border:1.5px solid {border}; color:{fg}; "
        f"border-radius:8px; padding:4px 10px; font-weight:700; font-size:1.25rem; line-height:1.2;'>"
        f"{ev.confidence_score:.{conf_dec}f} <span style='font-size:0.72rem; font-weight:600;'>{tier}</span></div>",
        unsafe_allow_html=True,
    )
    m[5].metric("Your label", f"{LABEL_ICONS[current]} {current}" if current else "—")
    if ev.description:
        extra_ch = f" · All channels: {', '.join(ev.channels)}" if len(ev.channels) > 5 else ""
        st.caption(f"Detector / source details: **{ev.description}**{extra_ch}")

    display_channels = list(channels)
    display_mode = st.session_state.get("channel_display_mode", "Event neighborhood")
    if display_mode == "Event neighborhood":
        neighborhood = select_event_neighborhood(
            list(ev.channels),
            pool,
            channels,
            "bipolar" if cfg["bipolar"] else "monopolar",
            int(st.session_state.get("channel_neighborhood_size", 1)),
            computed_bipolar=compute_bipolar,
        )
        display_channels = neighborhood.channels
        if neighborhood.status != "ok":
            st.warning(neighborhood.message)
        st.caption(
            f"Active display: **Event neighborhood** · "
            f"**{len(display_channels)} displayed traces** / **{len(channels)} selected traces**. "
            "Omitted channels may still contain relevant activity."
        )
    else:
        st.caption(
            f"Active display: **All selected channels** · "
            f"**{len(display_channels)} displayed traces** / **{len(channels)} selected traces**."
        )

    # ---- plot (only the open tab is rendered, so the 3D view costs nothing while reviewing traces)
    tab_traces, tab_brain = st.tabs(["📈 Traces", "🧠 3D brain"], key="view_tab", on_change="rerun")
    if tab_traces.open:
        with tab_traces:
            render_traces(recording, ev, display_channels, compute_bipolar, cfg)
    if tab_brain.open:
        with tab_brain:
            render_brain(info, electrodes, pool, display_channels, compute_bipolar, ev)

    # ---- annotation controls
    ev_dict = {
        "event_id": str(ev.event_id),
        "subject_id": str(ev.subject_id),
        "onset_sec": float(ev.onset_sec),
        "duration_sec": float(ev.duration_sec),
        "channels": list(ev.channels),
    }
    notes_key = f"notes_{ev.event_id}"
    if notes_key not in st.session_state:
        st.session_state[notes_key] = (store.get(str(ev.event_id), reviewer) or {}).get("notes", "") or ""
    st.text_input("Reviewer notes (saved with the next label)", key=notes_key)

    c = st.columns([1, 1, 1, 1, 1.15, 0.8])
    c[0].button("◀ Prev", key="btn_prev", shortcut="Left", on_click=go_to, args=(-1, n, False),
                width="stretch", disabled=(n == 0 or (idx == 0 and pinned is None)))
    for col, label in zip(c[1:4], LABELS):
        col.button(
            f"{LABEL_ICONS[label]} {label}",
            key=f"btn_{label.lower().replace('-', '_')}",
            shortcut=LABEL_SHORTCUTS[label],
            on_click=apply_label,
            args=(label, store, cands, ev_dict, reviewer, can_scan_more),
            type="primary" if label == current else "secondary",
            width="stretch",
        )
    next_label = "Scan next ▶" if (idx >= n - 1 and can_scan_more and pinned is None) else "Next ▶"
    c[4].button(next_label, key="btn_next", shortcut="Right", on_click=go_to, args=(1, n, can_scan_more),
                width="stretch", disabled=(n == 0 or (idx >= n - 1 and not can_scan_more and pinned is None)))
    c[5].button("✖ Clear label", key="btn_clear", on_click=clear_label, args=(store, str(ev.event_id), reviewer),
                disabled=current is None, width="stretch")

    st.caption(
        "**Shortcuts:** `1` IED · `2` Non-IED · `3` Uncertain (labels auto-advance to the next unannotated event, "
        "scanning forward automatically on long recordings) · `←` / `→` previous / next event."
    )

    # ---- navigation + review table (includes active candidates + previously saved & visited events)
    jump_ids, extra_by_id, jump_labels = _build_jump_catalog(cands, store, reviewer, info.key)
    if str(ev.event_id) in jump_ids:
        st.session_state.jump_sel_id = str(ev.event_id)
    st.selectbox(
        "Jump to event (active + previously visited / saved)",
        jump_ids,
        key="jump_sel_id",
        on_change=_on_jump,
        args=(cands, extra_by_id),
        format_func=lambda eid: jump_labels.get(eid, eid),
    )

    render_confidence_overview(
        cands,
        -1 if pinned is not None else idx,
        done,
        expert=cfg["source"] == SOURCE_EXPERT,
        scan_incomplete=can_scan_more,
        model_name=active_model,
    )

    df = store.df
    with st.expander(f"Annotations for this recording ({len(df)})", expanded=False):
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button(
            "⬇ Download annotations (TSV)",
            df.to_csv(sep="\t", index=False).encode(),
            file_name=store.path.name,
            mime="text/tab-separated-values",
            disabled=df.empty,
        )


main()
