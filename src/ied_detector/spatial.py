"""Electrode locations, atlas labelling and template-brain assets for the 3D brain view.

Independent of Streamlit. Coordinates are MNI152 mm (BIDS ``*_electrodes.tsv`` + ``*_coordsystem.json``).

Brain assets (fetched once with nilearn, then cached as one compact ``.npz``):

* cortex: fsaverage5 pial surface (~10k vertices / hemisphere) with Destrieux (aparc.a2009s) labels.
  fsaverage lives in MNI305 space; a FreeSurfer MNI305->MNI152 affine is applied, residual template
  mismatch with the electrodes is a few mm, so the view is approximate (visualisation only).
* volume: Harvard-Oxford cortical + subcortical max-probability atlas (FSL MNI152, 1 mm) used to label
  contacts (deep structures such as hippocampus, amygdala and insula included).
* subcortical: low-poly hippocampus / amygdala meshes extracted from the volume atlas.
"""

from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ied_detector.signal_utils import bipolar_parts, is_bipolar_name, shaft_of, split_contact

ASSET_VERSION = 1
DEFAULT_ASSET_DIR = Path(__file__).resolve().parents[2] / ".cache" / "brain_assets"
NEAREST_RADIUS_MM = 5.0
HEMISPHERES = {"L": "Left", "R": "Right"}
OUTSIDE_LABEL = "Outside atlas"
SUBCORTICAL_MESHES = ("Left Hippocampus", "Right Hippocampus", "Left Amygdala", "Right Amygdala")
# FreeSurfer "CoordinateSystems" wiki: MNI305 (fsaverage) -> MNI152.
MNI305_TO_MNI152 = np.array(
    [
        [0.9975, -0.0073, 0.0176, -0.0429],
        [0.0146, 1.0009, -0.0024, 1.5496],
        [-0.0130, -0.0093, 0.9971, 1.1840],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
_NON_GRAY = ("White Matter", "Lateral Ventricle")  # sub-atlas labels never used as a contact's nearest region
_UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}


# --------------------------------------------------------------------------- electrodes
def _candidate_prefixes(stem: str) -> list[str]:
    """``sub-01_ses-1_task-x_ieeg`` -> ``[sub-01_ses-1_task-x, sub-01_ses-1, sub-01]`` (BIDS inheritance)."""
    parts = stem.removesuffix("_ieeg").split("_")
    return ["_".join(parts[:i]) for i in range(len(parts), 0, -1)]


def find_electrodes_file(recording_path: Path) -> Path | None:
    """BIDS ``*_electrodes.tsv`` for a recording (or a ``<stem>_electrodes.tsv`` sidecar next to a parquet)."""
    recording_path = Path(recording_path)
    folder = recording_path.parent
    prefixes = _candidate_prefixes(recording_path.stem)
    for prefix in prefixes:
        if (p := folder / f"{prefix}_electrodes.tsv").exists():
            return p
        if hits := sorted(folder.glob(f"{prefix}_*electrodes.tsv")):
            return hits[0]
    subject = prefixes[-1]
    if subject.startswith("sub-"):
        for parent in recording_path.parents:
            if (parent / "dataset_description.json").exists():
                if hits := sorted((parent / subject).glob(f"**/{subject}*_electrodes.tsv")):
                    return hits[0]
                break
    return None


def _read_coordsystem(electrodes_path: Path) -> dict:
    stem = electrodes_path.name.removesuffix("electrodes.tsv")
    candidates = [
        electrodes_path.with_name(f"{stem}coordsystem.json"),
        *sorted(electrodes_path.parent.glob("*coordsystem.json")),
    ]
    for path in candidates:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except (OSError, ValueError):
                return {}
    return {}


def load_electrodes(recording_path: Path | str) -> pd.DataFrame | None:
    """Contacts with valid coordinates as ``name, x, y, z`` (mm), or ``None`` when no coordinates exist.

    ``df.attrs`` holds ``coordinate_system``, ``coordinate_units`` and ``source`` (the TSV path).
    """
    path = find_electrodes_file(Path(recording_path))
    if path is None:
        return None
    df = pd.read_csv(path, sep="\t", na_values=["n/a", "N/A", "nan", ""], dtype={"name": str})
    if not {"name", "x", "y", "z"} <= set(df.columns):
        return None
    df = df[["name", "x", "y", "z"]].copy()
    df[["x", "y", "z"]] = df[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
    df["name"] = df["name"].astype(str).str.strip()
    df = df.dropna().drop_duplicates("name").reset_index(drop=True)
    if df.empty:
        return None
    coords = _read_coordsystem(path)
    units = str(coords.get("iEEGCoordinateUnits", "mm")).lower()
    df[["x", "y", "z"]] = df[["x", "y", "z"]].astype(float) * _UNIT_TO_MM.get(units, 1.0)
    df.attrs.update(
        coordinate_system=str(coords.get("iEEGCoordinateSystem", "unknown")),
        coordinate_units="mm",
        source=str(path),
    )
    return df


def hemisphere_of(x: float | np.ndarray):
    """``"L"`` for x < 0 (MNI, RAS), else ``"R"``."""
    return np.where(np.asarray(x) < 0, "L", "R") if np.ndim(x) else ("L" if x < 0 else "R")


def assign_regions(electrodes: pd.DataFrame, assets: BrainAssets | None = None) -> pd.DataFrame:
    """Add ``shaft``, ``hemisphere``, ``region`` and ``region_dist_mm`` (0 = inside the labelled region).

    Contacts in white matter / outside the atlas get the nearest grey-matter region within
    ``NEAREST_RADIUS_MM``; otherwise the raw atlas label (e.g. white matter) or ``OUTSIDE_LABEL``.
    With ``assets=None`` the cached assets are loaded (may download on first use).
    """
    assets = assets or load_brain_assets()
    out = electrodes.copy()
    xyz = out[["x", "y", "z"]].to_numpy(float)
    labels = [assets.region_at(p) for p in xyz]
    out["shaft"] = [shaft_of(n) for n in out["name"]]
    out["hemisphere"] = hemisphere_of(xyz[:, 0]) if len(out) else []
    out["region"] = [r for r, _ in labels]
    out["region_dist_mm"] = [round(d, 1) for _, d in labels]
    return out


def _lookup(electrodes: pd.DataFrame) -> dict[str, pd.Series]:
    rows = {str(r["name"]): r for _, r in electrodes.iterrows()}
    rows.update({k.lower(): v for k, v in list(rows.items()) if k.lower() not in rows})
    return rows


POSITION_COLUMNS = ["channel", "kind", "contacts", "shaft", "x", "y", "z", "hemisphere", "region", "regions"]


def channel_positions(channel_names: list[str], electrodes: pd.DataFrame) -> pd.DataFrame:
    """3D position of each channel that can be located, in input order.

    Monopolar contacts use their own coordinates; bipolar channels (``"LA1-LA2"``) sit at the midpoint of
    their two contacts and are skipped when either contact lacks coordinates. ``regions`` is a tuple with
    the region of each contact; ``region`` is a readable summary. Expects ``assign_regions`` output
    (``region`` defaults to ``"Unknown"`` otherwise).
    """
    rows = _lookup(electrodes)

    def get(name: str):
        return rows.get(name) if name in rows else rows.get(name.lower())

    out = []
    for ch in channel_names:
        parts = bipolar_parts(ch) if is_bipolar_name(ch) else None
        contacts = parts or (ch,)
        found = [get(c) for c in contacts]
        if any(f is None for f in found):
            continue
        xyz = np.mean([[f["x"], f["y"], f["z"]] for f in found], axis=0)
        regions = tuple(str(f.get("region", "Unknown")) for f in found)
        out.append(
            {
                "channel": ch,
                "kind": "bipolar" if parts else "contact",
                "contacts": tuple(contacts),
                "shaft": shaft_of(ch),
                "x": float(xyz[0]),
                "y": float(xyz[1]),
                "z": float(xyz[2]),
                "hemisphere": str(hemisphere_of(float(xyz[0]))),
                "region": " / ".join(dict.fromkeys(regions)),
                "regions": regions,
            }
        )
    return pd.DataFrame(out, columns=POSITION_COLUMNS)


def filter_channels_spatially(
    positions: pd.DataFrame,
    hemispheres: list[str] | set[str] | None = None,
    regions: list[str] | set[str] | None = None,
) -> list[str]:
    """Channels of ``positions`` in any of ``hemispheres`` (``"L"``/``"R"``) and touching any of ``regions``.

    ``None`` / empty disables that criterion. A bipolar channel matches a region if either contact lies in it.
    """
    keep = np.ones(len(positions), dtype=bool)
    if hemispheres:
        keep &= positions["hemisphere"].isin(set(hemispheres)).to_numpy()
    if regions:
        wanted = set(regions)
        keep &= np.array([bool(wanted.intersection(r)) for r in positions["regions"]], dtype=bool)
    return positions["channel"][keep].tolist()


def sorted_contacts(names: list[str]) -> list[str]:
    """Contacts ordered by contact number (for drawing a shaft as a line)."""
    return sorted(names, key=lambda n: (split_contact(n)[1] is None, split_contact(n)[1] or 0, n))


# --------------------------------------------------------------------------- brain assets
@dataclass(frozen=True)
class BrainAssets:
    """Template meshes and atlases. Cortex meshes are already in (approximate) MNI152 mm."""

    cortex: dict[str, dict[str, np.ndarray]]  # "L"/"R" -> vertices (n,3) f4, faces (m,3) i4, labels (n,) i2
    cortex_names: list[str]  # Destrieux region names, indexed by ``labels``
    volume: np.ndarray  # (X, Y, Z) int16 index into ``volume_names``, 0 = unlabelled
    affine: np.ndarray  # voxel -> MNI152 mm
    volume_names: list[str]
    volume_gray: np.ndarray  # bool per volume name: eligible as nearest region
    subcortical: dict[str, dict[str, np.ndarray]]  # name -> vertices, faces

    def region_at(self, xyz: np.ndarray, radius_mm: float = NEAREST_RADIUS_MM) -> tuple[str, float]:
        """Atlas region at an MNI152 point and its distance (0 when inside; nearest grey region otherwise)."""
        inv = np.linalg.inv(self.affine)
        ijk = np.rint(inv[:3, :3] @ np.asarray(xyz, float) + inv[:3, 3]).astype(int)
        shape = np.array(self.volume.shape)
        inside = bool(np.all((ijk >= 0) & (ijk < shape)))
        here = int(self.volume[tuple(ijk)]) if inside else 0
        if here and self.volume_gray[here]:
            return self.volume_names[here], 0.0
        vox = np.abs(np.diag(self.affine)[:3])
        r = np.ceil(radius_mm / vox).astype(int)
        lo, hi = np.maximum(ijk - r, 0), np.minimum(ijk + r + 1, shape)
        if np.all(hi > lo):
            block = self.volume[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
            idx = np.argwhere(self.volume_gray[block])
            if len(idx):
                d = np.linalg.norm((idx + lo - ijk) * vox, axis=1)
                best = int(np.argmin(d))
                if d[best] <= radius_mm:
                    return self.volume_names[int(block[tuple(idx[best])])], float(d[best])
        if here:
            return self.volume_names[here], 0.0
        return OUTSIDE_LABEL, float("nan")


def region_colors(n: int) -> np.ndarray:
    """Deterministic, well-spread pastel RGB colours (uint8) for ``n`` regions."""
    return np.array(
        [[round(255 * c) for c in colorsys.hls_to_rgb((i * 0.618034) % 1.0, 0.62, 0.55)] for i in range(n)],
        dtype=np.uint8,
    )


def _apply_affine(affine: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ affine[:3, :3].T + affine[:3, 3]


def _voxel_surface(mask: np.ndarray, affine: np.ndarray, iterations: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed boundary surface of a binary voxel mask (numpy-only alternative to marching cubes)."""
    from scipy import sparse

    m = np.pad(mask.astype(bool), 1)
    shape = np.array(m.shape) + 1  # corner grid
    quads = []
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        for step in (-1, 1):
            vox = np.argwhere(m & ~np.roll(m, -step, axis=axis))
            if not len(vox):
                continue
            corners = []
            order = square if step > 0 else square[::-1]
            for u, v in order:
                c = vox.copy()
                c[:, axis] += step > 0
                c[:, others[0]] += u
                c[:, others[1]] += v
                corners.append(np.ravel_multi_index(c.T, shape))
            quads.append(np.stack(corners, axis=1))
    q = np.concatenate(quads)
    uniq, inv = np.unique(q, return_inverse=True)
    q = inv.reshape(q.shape)
    faces = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int32)
    verts = np.stack(np.unravel_index(uniq, shape), axis=1).astype(float) - 1.0 - 0.5  # padding, voxel centres
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adj = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(verts),) * 2).tocsr()
    adj = ((adj + adj.T) > 0).astype(float)
    norm = sparse.diags(1.0 / np.asarray(adj.sum(axis=1)).ravel()) @ adj
    for _ in range(iterations):  # Taubin smoothing (shrink-free)
        for lam in (0.5, -0.53):
            verts = verts + lam * (norm @ verts - verts)
    return _apply_affine(affine, verts).astype(np.float32), faces


def _build_assets(data_dir: Path) -> dict[str, np.ndarray]:
    from nilearn import datasets

    fs = datasets.load_fsaverage("fsaverage5")
    destrieux = datasets.fetch_atlas_surf_destrieux(data_dir=str(data_dir), verbose=0)
    cortex_names = [str(n) for n in destrieux["labels"]]
    arrays: dict[str, np.ndarray] = {"cortex_names": np.array(cortex_names)}
    for hemi, part, key in (("L", "left", "map_left"), ("R", "right", "map_right")):
        mesh = fs["pial"].parts[part]
        vertices = _apply_affine(MNI305_TO_MNI152, np.asarray(mesh.coordinates, float))
        arrays[f"{hemi}_vertices"] = vertices.astype(np.float32)
        arrays[f"{hemi}_faces"] = np.asarray(mesh.faces, dtype=np.int32)
        arrays[f"{hemi}_labels"] = np.asarray(destrieux[key], dtype=np.int16)

    cort = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm", data_dir=str(data_dir), verbose=0)
    sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm", data_dir=str(data_dir), verbose=0)
    affine = cort["maps"].affine
    cort_vol = np.asarray(cort["maps"].dataobj).astype(np.int16)
    sub_vol = np.asarray(sub["maps"].dataobj).astype(np.int16)
    i = np.arange(cort_vol.shape[0])
    x_mm = _apply_affine(affine, np.c_[i, np.zeros_like(i), np.zeros_like(i)])[:, 0]
    left = (x_mm < 0)[:, None, None]

    names = ["Unknown"]
    volume = np.zeros(cort_vol.shape, dtype=np.int16)
    for k, label in enumerate(cort["labels"]):
        if k == 0:
            continue
        for hemi_mask, hemi in ((left, "Left"), (~left, "Right")):
            names.append(f"{hemi} {label}")
            volume[(cort_vol == k) & hemi_mask] = len(names) - 1
    for k, label in enumerate(sub["labels"]):
        if k == 0 or str(label).endswith("Cerebral Cortex"):
            continue  # cortex comes from the cortical atlas
        names.append(str(label))
        region = sub_vol == k
        if any(s in label for s in _NON_GRAY):
            volume[region & (volume == 0)] = len(names) - 1  # white matter never overrides cortex
        else:
            volume[region] = len(names) - 1
    arrays.update(
        volume=volume,
        affine=affine.astype(float),
        volume_names=np.array(names),
        volume_gray=np.array([i > 0 and not any(s in n for s in _NON_GRAY) for i, n in enumerate(names)]),
    )

    sub_affine = affine @ np.diag([2.0, 2.0, 2.0, 1.0])  # meshes from a 2 mm downsampled mask: low-poly
    for name in SUBCORTICAL_MESHES:
        mask = volume == names.index(name)
        s = np.array(mask.shape) // 2 * 2
        mask2 = mask[: s[0], : s[1], : s[2]].reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2).mean((1, 3, 5)) >= 0.5
        verts, faces = _voxel_surface(mask2, sub_affine)
        arrays[f"sub::{name}::vertices"], arrays[f"sub::{name}::faces"] = verts, faces
    return arrays


def _from_arrays(a) -> BrainAssets:
    cortex = {h: {k: a[f"{h}_{k}"] for k in ("vertices", "faces", "labels")} for h in ("L", "R")}
    subcortical = {
        name: {"vertices": a[f"sub::{name}::vertices"], "faces": a[f"sub::{name}::faces"]}
        for name in SUBCORTICAL_MESHES
        if f"sub::{name}::vertices" in a
    }
    return BrainAssets(
        cortex=cortex,
        cortex_names=[str(n) for n in a["cortex_names"]],
        volume=a["volume"],
        affine=a["affine"],
        volume_names=[str(n) for n in a["volume_names"]],
        volume_gray=a["volume_gray"].astype(bool),
        subcortical=subcortical,
    )


@lru_cache(maxsize=2)
def load_brain_assets(cache_dir: Path | str = DEFAULT_ASSET_DIR) -> BrainAssets:
    """Load the compact asset cache, building it (and downloading ~30 MB of atlases) on first use.

    Raw nilearn downloads go to ``<cache_dir>/nilearn_data``. Raises on download / build failure.
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / f"brain_assets_v{ASSET_VERSION}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as npz:
            return _from_arrays({k: npz[k] for k in npz.files})
    cache_dir.mkdir(parents=True, exist_ok=True)
    arrays = _build_assets(cache_dir / "nilearn_data")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return _from_arrays(arrays)
