"""Interactive sEEG/iEEG IED annotation GUI.

Run with:  uv run streamlit run app/annotator_gui.py
"""

from __future__ import annotations

import getpass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from brain_view import TEMPLATE_NOTE, brain_figure, cortex_traces, electrode_traces, subcortical_traces

from ied_detector.annotation_store import LABELS, AnnotationStore
from ied_detector.data_loader import (
    Recording,
    RecordingInfo,
    discover_recordings,
    generate_synthetic_recording,
    load_recording,
)
from ied_detector.displayer import BidsEventsDisplayer, DummyDisplayer
from ied_detector.signal_utils import (
    bandpass,
    bipolar_pairs,
    bipolar_parts,
    group_by_shaft,
    is_bipolar_name,
    notch,
    robust_scale,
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
SOURCE_EXPERT = "Expert annotations (BIDS events)"
SOURCE_RANDOM = "Random windows (DummyDisplayer)"

st.set_page_config(page_title="IED Annotator", page_icon="🧠", layout="wide")


# --------------------------------------------------------------------------- cached helpers
@st.cache_resource(max_entries=4, show_spinner="Loading recording…")
def _load(path: str, mtime: float, subject_id: str, recording_id: str, loader_kwargs: tuple) -> Recording:
    info = RecordingInfo(subject_id=subject_id, recording_id=recording_id, path=Path(path))
    return load_recording(info, **dict(loader_kwargs))


@st.cache_data(max_entries=16, show_spinner=False)
def _candidates(
    _recording: Recording, rec_key: str, mtime: float, source: str, n: int, seed: int, window_sec: float
) -> pd.DataFrame:
    if source == SOURCE_EXPERT:
        return BidsEventsDisplayer(window_sec=window_sec).get_candidates(_recording)
    return DummyDisplayer(n_candidates=n, seed=seed, window_sec=window_sec).get_candidates(_recording)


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


# --------------------------------------------------------------------------- sidebar
def sidebar() -> dict:
    sb = st.sidebar
    sb.header("📂 Data")
    data_dir = Path(sb.text_input("Data directory", str(REPO_ROOT / "data"))).expanduser()
    recordings = discover_recordings(data_dir)

    with sb.expander("Parquet format (.parquet files only)", expanded=False):
        layout = st.selectbox("Layout", ["wide", "long"], help="wide: one column per channel; long: time/channel/value")
        time_col = st.text_input("Time column (optional)", "time")
        ch_col = st.text_input("Channel column (long layout)", "channel", disabled=layout != "long")
        val_col = st.text_input("Value column (long layout)", "value", disabled=layout != "long")
        fallback = st.number_input("Fallback sfreq (Hz, 0 = none)", min_value=0.0, value=0.0, step=1.0)
    loader_kwargs = (
        ("layout", layout),
        ("time_column", time_col),
        ("channel_column", ch_col),
        ("value_column", val_col),
        ("fallback_sfreq", fallback or None),
    )

    if not recordings:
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

    info = sb.selectbox("Recording (subject / recording)", recordings, format_func=lambda r: r.key)
    reviewer = sb.text_input("Reviewer", getpass.getuser()).strip()
    ann_dir = Path(sb.text_input("Annotations directory", str(REPO_ROOT / "outputs" / "annotations"))).expanduser()

    sb.header("🎯 Candidates")
    sources = [SOURCE_EXPERT, SOURCE_RANDOM] if BidsEventsDisplayer.is_available(info.path) else [SOURCE_RANDOM]
    source = sb.radio("Candidate source", sources)
    n_cand, seed = 0, 0
    if source == SOURCE_RANDOM:
        n_cand = int(sb.number_input("Number of candidates", 1, 5000, 20))
        seed = int(sb.number_input("Random seed", 0, 2**31 - 1, 0))
    win = float(sb.number_input("Candidate window (s)", 0.05, 10.0, 0.3, step=0.05))

    sb.header("📈 Display")
    pad = sb.slider("Context padding ± (s)", 0.5, 10.0, 2.0, 0.5)
    montage = sb.radio(
        "Montage",
        ["Monopolar", "Bipolar"],
        horizontal=True,
        help="Monopolar: single contacts as recorded. Bipolar: the file's own bipolar channels (e.g. LA1-LA2) "
        "if it has any, otherwise adjacent-contact differences computed from the monopolar contacts.",
    )
    c1, c2 = sb.columns(2)
    use_bp = c1.toggle("Bandpass", value=True)
    use_notch = c2.toggle("Notch", value=True)
    bp = sb.slider("Bandpass (Hz)", 0.1, 500.0, (1.0, 70.0), 0.1, disabled=not use_bp)
    notch_freq = sb.radio("Line frequency (Hz)", [50, 60], horizontal=True, disabled=not use_notch)
    overlay_raw = sb.toggle(
        "Overlay unfiltered traces",
        value=False,
        disabled=not (use_bp or use_notch),
        help="Draw the unfiltered signal in grey behind each filtered trace to see what the filters change.",
    )
    gain = sb.slider("Gain", 0.1, 10.0, 1.0, 0.1, help="Amplitude multiplier of every trace.")
    row_px = sb.slider("Row height (px)", 12, 80, 28, 2, help="Vertical space per channel; changes the plot height.")

    return dict(
        info=info,
        loader_kwargs=loader_kwargs,
        reviewer=reviewer,
        ann_dir=ann_dir,
        source=source,
        n_cand=n_cand,
        seed=seed,
        win=win,
        pad=pad,
        bipolar=montage == "Bipolar",
        bandpass=bp if use_bp else None,
        notch=notch_freq if use_notch else None,
        overlay_raw=overlay_raw,
        gain=gain,
        row_px=row_px,
    )


def montage_pool(recording: Recording, bipolar: bool) -> tuple[list[str], bool]:
    """Channels offered for the montage, and whether bipolar pairs must be computed from them."""
    file_bipolar = [c for c in recording.ch_names if is_bipolar_name(c)]
    monopolar = [c for c in recording.ch_names if not is_bipolar_name(c)]
    if bipolar and file_bipolar:
        return file_bipolar, False
    return (monopolar or recording.ch_names), bipolar


def spatial_filter(positions: pd.DataFrame | None) -> set[str] | None:
    """Sidebar hemisphere / atlas-region filter; returns the allowed channels, or ``None`` when inactive."""
    sb = st.sidebar
    if positions is None or positions.empty:
        sb.radio("Hemisphere", list(HEMI_CHOICES), horizontal=True, disabled=True,
                 help="Spatial filters need electrode coordinates, which this recording does not have.")
        sb.multiselect("Atlas regions", [], disabled=True, placeholder="No electrode coordinates")
        return None
    hemi = sb.radio("Hemisphere", list(HEMI_CHOICES), horizontal=True, help=SPATIAL_HELP)
    counts = pd.Series([r for rs in positions["regions"] for r in dict.fromkeys(rs)]).value_counts()
    regions = sb.multiselect(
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
    """Shaft + spatial (intersection) + per-channel selection of the montage's channels."""
    shafts = group_by_shaft(pool)
    sb = st.sidebar
    chosen_shafts = sb.multiselect(
        "Probes / shafts", list(shafts), default=list(shafts),
        help="Combined with the hemisphere / region filters below as an intersection.",
    )
    allowed = spatial_filter(positions)
    options = [ch for s in chosen_shafts for ch in shafts[s] if allowed is None or ch in allowed]
    label = "Contacts (bipolar pairs computed from these)" if compute else "Channels"
    return sb.multiselect(label, options, default=options)


# --------------------------------------------------------------------------- signal + plot
def prepare_traces(recording: Recording, event: pd.Series, channels: list[str], compute_bipolar: bool, cfg: dict):
    """Return ``(times, filtered, unfiltered, names)`` for the event's context window.

    ``unfiltered`` is only mean-removed, for the raw overlay and the spectral summary.
    """
    tmin = event.onset_sec - cfg["pad"]
    tmax = event.onset_sec + event.duration_sec + cfg["pad"]
    margin = FILTER_MARGIN_SEC if (cfg["bandpass"] or cfg["notch"]) else 0.0
    times, data, names = recording.get_window(tmin - margin, tmax + margin, channels)
    data = data.astype(np.float64)
    if compute_bipolar:
        data, names, _ = to_bipolar(data, names)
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


def build_figure(times, data, raw, names, event: pd.Series, cfg: dict) -> go.Figure:
    offset_step = TRACE_SPACING_STD * robust_scale(data)
    event_channels = set(event.channels)
    offsets = -np.arange(len(names)) * offset_step
    overlay = cfg["overlay_raw"] and (cfg["bandpass"] or cfg["notch"])
    fig = go.Figure()
    for name, trace, raw_trace, off in zip(names, data, raw, offsets):
        hl = is_event_trace(name, event_channels)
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
        fig.add_trace(
            go.Scattergl(
                x=times,
                y=off + cfg["gain"] * trace,
                customdata=trace,
                name=name,
                legendgroup=name,
                mode="lines",
                line=dict(width=1.4 if hl else 0.9, color=EVENT_COLOR if hl else TRACE_COLOR),
                hovertemplate="<b>%{fullData.name}</b><br>t = %{x:.4f} s<br>amp = %{customdata:.2f}<extra></extra>",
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
        legend=dict(title="Channels (click to toggle)", itemsizing="constant"),
        xaxis=dict(title="Time (s)", showgrid=True, gridcolor="#eee", zeroline=False),
        yaxis=dict(
            tickvals=offsets,
            ticktext=[
                f"<span style='color:{EVENT_COLOR}'><b>{n}</b></span>" if is_event_trace(n, event_channels) else n
                for n in names
            ],
            showgrid=False,
            zeroline=False,
        ),
    )
    return fig


def plot_caption(sfreq: float, raw: np.ndarray, cfg: dict, compute_bipolar: bool) -> str:
    """Legend for colours/montage plus how much the display filters can change this window."""
    montage = (
        "computed adjacent-contact bipolar" if compute_bipolar
        else "bipolar channels stored in the file" if cfg["bipolar"]
        else "monopolar contacts"
    )
    text = (
        ":red[**Red**] = channels listed for this candidate (bipolar traces are red if either contact is listed); "
        f":orange[orange band] = candidate window. Montage: {montage}."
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
    st.plotly_chart(
        build_figure(times, data, raw, names, ev, cfg),
        width="stretch",
        config={"scrollZoom": True, "displaylogo": False},
    )
    st.caption(plot_caption(recording.sfreq, raw, cfg, compute_bipolar))


def displayed_names(channels: list[str], compute_bipolar: bool) -> list[str]:
    """Trace names the viewer shows for ``channels`` (same rule as ``prepare_traces``)."""
    return [f"{a}-{b}" for a, b in bipolar_pairs(channels)] if compute_bipolar else list(channels)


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


def go_to(delta: int, n: int) -> None:
    st.session_state.idx = int(np.clip(st.session_state.idx + delta, 0, n - 1))


def apply_label(label: str, store: AnnotationStore, cands: pd.DataFrame, reviewer: str) -> None:
    ev = cands.iloc[st.session_state.idx]
    store.annotate(
        event_id=ev.event_id,
        subject_id=ev.subject_id,
        onset_sec=ev.onset_sec,
        duration_sec=ev.duration_sec,
        channels=ev.channels,
        label=label,
        reviewer=reviewer,
        notes=st.session_state.get(f"notes_{ev.event_id}", ""),
    )
    nxt = next_unlabelled(cands, labelled_ids(store, reviewer), st.session_state.idx)
    if nxt is None:
        st.session_state.flash = "🎉 All candidate events have been reviewed."
        go_to(1, len(cands))
    else:
        st.session_state.idx = nxt


def clear_label(store: AnnotationStore, event_id: str, reviewer: str) -> None:
    store.remove(event_id, reviewer)


def jump(n: int) -> None:
    st.session_state.idx = int(np.clip(st.session_state.jump_sel, 0, n - 1))


# --------------------------------------------------------------------------- main
def main() -> None:
    cfg = sidebar()
    info: RecordingInfo = cfg["info"]
    mtime = info.path.stat().st_mtime

    try:
        recording = _load(str(info.path), mtime, info.subject_id, info.recording_id, cfg["loader_kwargs"])
    except Exception as exc:  # noqa: BLE001 - surface any loader error in the UI
        st.error(f"Failed to load `{info.path}`: {exc}")
        st.stop()
    pool, compute_bipolar = montage_pool(recording, cfg["bipolar"])
    tsv = find_electrodes_file(info.path)
    electrodes = _electrodes(str(info.path), tsv.stat().st_mtime, brain_assets() is not None) if tsv else None
    positions = None if electrodes is None else positions_for(electrodes, pool)
    channels = channel_selector(pool, compute_bipolar, positions)

    if not cfg["reviewer"]:
        st.warning("Enter a reviewer name in the sidebar to start annotating.")
        st.stop()

    cands = _candidates(recording, info.key, mtime, cfg["source"], cfg["n_cand"], cfg["seed"], cfg["win"])
    n = len(cands)
    if n == 0:
        st.info("This recording has no candidate events for the selected source.")
        st.stop()
    store_key = (str(cfg["ann_dir"]), recording.subject_id, recording.recording_id)
    if st.session_state.get("store_key") != store_key:
        st.session_state.store = AnnotationStore(recording.subject_id, recording.recording_id, cfg["ann_dir"])
        st.session_state.store_key = store_key
    store: AnnotationStore = st.session_state.store
    reviewer = cfg["reviewer"]
    done = labelled_ids(store, reviewer)

    ctx = (store_key, reviewer, cfg["source"], cfg["n_cand"], cfg["seed"], cfg["win"])
    if st.session_state.get("ctx") != ctx:
        st.session_state.ctx = ctx
        first = next_unlabelled(cands, done, -1)
        st.session_state.idx = first if first is not None else 0
    st.session_state.idx = int(np.clip(st.session_state.idx, 0, n - 1))
    idx = st.session_state.idx
    ev = cands.iloc[idx]

    # ---- header
    st.title("🧠 IED Annotator")
    st.caption(
        f"**{info.key}** · {len(recording.ch_names)} channels · {recording.sfreq:g} Hz · "
        f"{recording.duration_sec:.1f} s · annotations → `{store.path}`"
    )
    if msg := st.session_state.pop("flash", None):
        st.success(msg)

    reviewed = sum(eid in done for eid in cands.event_id)
    st.progress(reviewed / n, text=f"Reviewed {reviewed} / {n} events")

    current = done.get(ev.event_id)
    m = st.columns([1, 1, 1, 2, 1, 1])
    m[0].metric("Event", f"{idx + 1} / {n}")
    m[1].metric("Onset (s)", f"{ev.onset_sec:.3f}")
    m[2].metric("Duration (s)", f"{ev.duration_sec:.3f}")
    m[3].metric("Channels", ", ".join(ev.channels) or "—")
    m[4].metric("Confidence", f"{ev.confidence_score:.2f}")
    m[5].metric("Your label", f"{LABEL_ICONS[current]} {current}" if current else "—")
    if ev.description:
        st.caption(f"Source annotation: **{ev.description}**")

    # ---- plot (only the open tab is rendered, so the 3D view costs nothing while reviewing traces)
    tab_traces, tab_brain = st.tabs(["📈 Traces", "🧠 3D brain"], key="view_tab", on_change="rerun")
    if tab_traces.open:
        with tab_traces:
            render_traces(recording, ev, channels, compute_bipolar, cfg)
    if tab_brain.open:
        with tab_brain:
            render_brain(info, electrodes, pool, channels, compute_bipolar, ev)

    # ---- annotation controls
    notes_key = f"notes_{ev.event_id}"
    if notes_key not in st.session_state:
        st.session_state[notes_key] = (store.get(ev.event_id, reviewer) or {}).get("notes", "") or ""
    st.text_input("Reviewer notes (saved with the next label)", key=notes_key)

    c = st.columns([1, 1, 1, 1, 1, 0.8])
    c[0].button("◀ Prev", key="btn_prev", shortcut="Left", on_click=go_to, args=(-1, n),
                width="stretch", disabled=idx == 0)
    for col, label in zip(c[1:4], LABELS):
        col.button(
            f"{LABEL_ICONS[label]} {label}",
            key=f"btn_{label.lower().replace('-', '_')}",
            shortcut=LABEL_SHORTCUTS[label],
            on_click=apply_label,
            args=(label, store, cands, reviewer),
            type="primary" if label == current else "secondary",
            width="stretch",
        )
    c[4].button("Next ▶", key="btn_next", shortcut="Right", on_click=go_to, args=(1, n),
                width="stretch", disabled=idx >= n - 1)
    c[5].button("✖ Clear label", key="btn_clear", on_click=clear_label, args=(store, ev.event_id, reviewer),
                disabled=current is None, width="stretch")

    st.caption(
        "**Shortcuts:** `1` IED · `2` Non-IED · `3` Uncertain (labels auto-advance to the next unannotated event) "
        "· `←` / `→` previous / next event."
    )

    # ---- navigation + review table
    st.session_state.jump_sel = idx
    st.selectbox(
        "Jump to event",
        range(n),
        key="jump_sel",
        on_change=jump,
        args=(n,),
        format_func=lambda i: (
            f"#{i + 1}  t={cands.onset_sec.iloc[i]:.2f}s  [{', '.join(cands.channels.iloc[i])}]  "
            f"{LABEL_ICONS.get(done.get(cands.event_id.iloc[i]), '⚪')} {done.get(cands.event_id.iloc[i], 'unlabelled')}"
        ),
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
