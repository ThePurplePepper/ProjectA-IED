"""Plotly 3D brain figure for the annotator: template cortex + subcortical meshes + electrode contacts.

Static brain traces are built once (cached by the caller); per candidate only electrode traces change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

from ied_detector.spatial import BrainAssets, region_colors, sorted_contacts

EVENT_COLOR = "#d62728"
MEDIAL_WALL = {"Unknown", "Medial_wall"}
MEDIAL_COLOR = "rgb(200,200,200)"
SUBCORTICAL_COLORS = {"Hippocampus": "rgb(255,196,0)", "Amygdala": "rgb(0,170,140)"}
SHAFT_PALETTE = qualitative.Dark24
TEMPLATE_NOTE = "fsaverage5 template (MNI305→MNI152 affine); approximate, few-mm offset possible"
_LIGHTING = dict(ambient=0.55, diffuse=0.6, specular=0.05, roughness=0.9)


def _submesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, inv = np.unique(faces, return_inverse=True)
    return vertices[used], inv.reshape(faces.shape).astype(np.int32)


def _mesh(vertices, faces, **kw) -> go.Mesh3d:
    # Contiguous float32 / uint16 arrays are sent as compact base64 typed arrays.
    v = [np.ascontiguousarray(vertices[:, d], dtype=np.float32) for d in range(3)]
    f = [np.ascontiguousarray(faces[:, d], dtype=np.uint16 if len(vertices) < 65536 else np.int32) for d in range(3)]
    return go.Mesh3d(
        x=v[0], y=v[1], z=v[2], i=f[0], j=f[1], k=f[2],
        flatshading=True, lighting=_LIGHTING, showscale=False, **kw,
    )


def cortex_traces(assets: BrainAssets, hemi: str, opacity: float) -> list[go.Mesh3d]:
    """One mesh per Destrieux region (so hover names the region and the legend toggles it)."""
    data = assets.cortex[hemi]
    labels, faces, verts = data["labels"], data["faces"], data["vertices"]
    a, b, c = labels[faces].T
    face_label = np.where(b == c, b, a)  # majority label of each triangle
    colors = region_colors(len(assets.cortex_names))
    hemi_name = "Left" if hemi == "L" else "Right"
    medial = [k for k, n in enumerate(assets.cortex_names) if n in MEDIAL_WALL]
    groups = [(f"{hemi} medial wall", medial, MEDIAL_COLOR)] + [
        (f"{hemi} {n}", [k], "rgb({},{},{})".format(*colors[k]))
        for k, n in enumerate(assets.cortex_names)
        if n not in MEDIAL_WALL
    ]
    traces = []
    for name, ks, color in groups:
        sel = np.isin(face_label, ks)
        if not sel.any():
            continue
        v, f = _submesh(verts, faces[sel])
        traces.append(
            _mesh(
                v, f, color=color, opacity=opacity, name=name, uid=f"ctx-{name}",
                legend="legend2", legendgroup=f"ctx-{hemi}",
                legendgrouptitle_text=f"{hemi_name} cortex (Destrieux)",
                hovertemplate=f"<b>{hemi_name}: {name[2:]}</b><br>{TEMPLATE_NOTE}<extra></extra>",
            )
        )
    return traces


def subcortical_traces(assets: BrainAssets, opacity: float) -> list[go.Mesh3d]:
    traces = []
    for name, mesh in assets.subcortical.items():
        color = next((c for k, c in SUBCORTICAL_COLORS.items() if k in name), "rgb(150,150,150)")
        traces.append(
            _mesh(
                mesh["vertices"], mesh["faces"], color=color, opacity=min(1.0, opacity * 2.5), name=name,
                uid=f"sub-{name}", legend="legend2", legendgroup="subcortical",
                legendgrouptitle_text="Subcortical (Harvard-Oxford)",
                hovertemplate=f"<b>{name}</b><br>Harvard-Oxford (FSL MNI152)<extra></extra>",
            )
        )
    return traces


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _hover(row: pd.Series, regions: dict[str, tuple[str, float]]) -> str:
    def region_txt(contact: str) -> str:
        name, dist = regions.get(contact, ("Unknown", float("nan")))
        return name if not dist else f"{name} (nearest, {dist:.1f} mm)"

    head = f"<b>{row.channel}</b>" + (" (bipolar midpoint)" if row.kind == "bipolar" else "")
    lines = [head, f"Shaft {row.shaft} · {'Left' if row.hemisphere == 'L' else 'Right'} hemisphere",
             f"MNI152 x={row.x:.1f} y={row.y:.1f} z={row.z:.1f} mm"]
    if row.kind == "bipolar":
        lines += [f"{c}: {region_txt(c)}" for c in row.contacts]
    else:
        lines.append(f"Region: {region_txt(row.channel)}")
    return "<br>".join(lines)


def electrode_traces(
    positions: pd.DataFrame, electrodes: pd.DataFrame, visible: set[str], event_channels: set[str], is_event
) -> list[go.Scatter3d]:
    """Per shaft: a thin line through its contacts plus markers for the montage's channels.

    Event channels are red and larger, channels shown in the trace viewer opaque, the rest faded.
    ``is_event(name, event_channels)`` decides the red highlight (same rule as the trace viewer).
    """
    regions = {r["name"]: (r["region"], r["region_dist_mm"]) for _, r in electrodes.iterrows()}
    shafts = list(dict.fromkeys(positions["shaft"]))
    contacts_by_shaft = electrodes.groupby("shaft")["name"].apply(list).to_dict()
    xyz = electrodes.set_index("name")[["x", "y", "z"]]
    traces = []
    for n, shaft in enumerate(shafts):
        color = SHAFT_PALETTE[n % len(SHAFT_PALETTE)]
        line = xyz.loc[sorted_contacts(contacts_by_shaft.get(shaft, []))]
        if len(line) > 1:
            traces.append(
                go.Scatter3d(
                    x=line.x, y=line.y, z=line.z, mode="lines", line=dict(color=color, width=3),
                    legendgroup=shaft, showlegend=False, hoverinfo="skip", uid=f"line-{shaft}",
                )
            )
        pts = positions[positions["shaft"] == shaft]
        hl = [is_event(c, event_channels) for c in pts.channel]
        shown = [c in visible for c in pts.channel]
        traces.append(
            go.Scatter3d(
                x=pts.x, y=pts.y, z=pts.z, mode="markers+text", name=shaft, legendgroup=shaft, uid=f"pts-{shaft}",
                text=[c if h else "" for c, h in zip(pts.channel, hl)], textposition="top center",
                textfont=dict(color=EVENT_COLOR, size=11),
                marker=dict(
                    size=[10 if h else 6 if s else 4 for h, s in zip(hl, shown)],
                    color=[(EVENT_COLOR if s else _rgba(EVENT_COLOR, 0.35)) if h else color if s else _rgba(color, 0.2)
                           for h, s in zip(hl, shown)],
                ),
                hovertext=[_hover(r, regions) for r in pts.itertuples()], hoverinfo="text",
            )
        )
    return traces


def brain_figure(static: list, electrodes: list, uirevision: str, height: int = 680) -> go.Figure:
    axis = dict(visible=False, showbackground=False)
    fig = go.Figure(data=[*static, *electrodes])
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        uirevision=uirevision,
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data", bgcolor="white",
                   camera=dict(eye=dict(x=-1.5, y=0.9, z=0.6))),
        legend=dict(title="Shafts", x=0, y=1, bgcolor="rgba(255,255,255,0.7)", groupclick="toggleitem"),
        legend2=dict(title="Regions (click to toggle)", x=1, xanchor="right", y=1, bgcolor="rgba(255,255,255,0.7)",
                     groupclick="toggleitem", font=dict(size=10), maxheight=0.9),
        hoverlabel=dict(align="left"),
    )
    return fig
