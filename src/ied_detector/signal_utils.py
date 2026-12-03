"""Display-only signal conditioning: filtering and bipolar re-referencing."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from scipy import signal

_CONTACT_RE = re.compile(r"^(?P<shaft>.*?)(?P<num>\d+)$")


def bandpass(data: np.ndarray, sfreq: float, l_freq: float | None = 1.0, h_freq: float | None = 70.0, order: int = 4):
    """Zero-phase Butterworth band/high/low-pass along the last axis. ``None`` disables an edge."""
    nyq = sfreq / 2.0
    l_freq = l_freq if l_freq and l_freq > 0 else None
    h_freq = h_freq if h_freq and h_freq < nyq else None
    if l_freq and h_freq:
        sos = signal.butter(order, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
    elif l_freq:
        sos = signal.butter(order, l_freq, btype="highpass", fs=sfreq, output="sos")
    elif h_freq:
        sos = signal.butter(order, h_freq, btype="lowpass", fs=sfreq, output="sos")
    else:
        return data
    return _safe_filtfilt(lambda x, padlen: signal.sosfiltfilt(sos, x, axis=-1, padlen=padlen), data)


def notch(data: np.ndarray, sfreq: float, freq: float = 50.0, harmonics: bool = True, quality: float = 30.0):
    """Zero-phase IIR notch at ``freq`` (and its harmonics below Nyquist if ``harmonics``)."""
    freqs = np.arange(freq, sfreq / 2.0, freq) if harmonics else [freq]
    for f in freqs:
        if f >= sfreq / 2.0:
            break
        b, a = signal.iirnotch(f, quality, fs=sfreq)
        data = _safe_filtfilt(lambda x, padlen: signal.filtfilt(b, a, x, axis=-1, padlen=padlen), data)
    return data


def _safe_filtfilt(fn, data: np.ndarray) -> np.ndarray:
    n = data.shape[-1]
    if n < 4:
        return data
    return fn(data, min(3 * 50, n - 1))


def split_contact(name: str) -> tuple[str, int | None]:
    """Split an sEEG contact name like ``"LA12"`` into ``("LA", 12)``."""
    m = _CONTACT_RE.match(name.strip())
    return (m["shaft"].strip(" -_'"), int(m["num"])) if m else (name, None)


def bipolar_parts(name: str) -> tuple[str, str] | None:
    """``("LA1", "LA2")`` or ``("P1-1", "P1-2")`` for a bipolar channel name, else ``None``.

    Both sides of the separating hyphen must look like valid contacts with a non-empty alphabetic
    shaft prefix and trailing contact number, so monopolar names like ``"P1-1"`` return ``None``.
    """
    s = name.strip()
    if "-" not in s:
        return None
    fallback: tuple[str, str] | None = None
    for i, ch in enumerate(s):
        if ch != "-":
            continue
        a, b = s[:i].strip(), s[i + 1 :].strip()
        if not (a and b and a[0].isalpha() and b[0].isalpha()):
            continue
        sa, na = split_contact(a)
        sb, nb = split_contact(b)
        if na is None or nb is None:
            continue
        if not (sa and sb and any(c.isalpha() for c in sa) and any(c.isalpha() for c in sb)):
            continue
        if sa == sb:
            return a, b
        if fallback is None:
            fallback = (a, b)
    return fallback


def is_bipolar_name(name: str) -> bool:
    return bipolar_parts(name) is not None


def shaft_of(name: str) -> str:
    """Electrode shaft of a contact (``"LA2"`` -> ``"LA"``) or bipolar channel (``"LA1-LA2"`` -> ``"LA"``)."""
    parts = bipolar_parts(name)
    return split_contact(parts[0] if parts else name)[0]


def group_by_shaft(ch_names: list[str]) -> dict[str, list[str]]:
    """Group channels (contacts and bipolar derivations) by electrode shaft, preserving the original order."""
    groups: dict[str, list[str]] = defaultdict(list)
    for ch in ch_names:
        groups[shaft_of(ch)].append(ch)
    return dict(groups)


def bipolar_pairs(ch_names: list[str]) -> list[tuple[str, str]]:
    """Adjacent-contact pairs per shaft (``A1-A2``, ``A2-A3``, ...), ordered by contact number.

    Channels that are already bipolar derivations are ignored.
    """
    pairs = []
    for chans in group_by_shaft([c for c in ch_names if not is_bipolar_name(c)]).values():
        numbered = sorted((n, ch) for ch in chans if (n := split_contact(ch)[1]) is not None)
        pairs.extend((a, b) for (_, a), (_, b) in zip(numbered, numbered[1:]))
    return pairs


def to_bipolar(data: np.ndarray, ch_names: list[str]) -> tuple[np.ndarray, list[str], list[tuple[str, str]]]:
    """Re-reference ``data`` (n_channels, n_samples) to adjacent-contact bipolar derivations."""
    idx = {ch: i for i, ch in enumerate(ch_names)}
    pairs = bipolar_pairs(ch_names)
    if not pairs:
        return data[:0], [], []
    out = np.vstack([data[idx[a]] - data[idx[b]] for a, b in pairs])
    return out, [f"{a}-{b}" for a, b in pairs], pairs


def robust_scale(data: np.ndarray) -> float:
    """Median (across channels) of the per-channel MAD-based std; used for trace spacing."""
    if data.size == 0:
        return 1.0
    mad = np.median(np.abs(data - np.median(data, axis=-1, keepdims=True)), axis=-1) * 1.4826
    scale = float(np.median(mad))
    return scale if np.isfinite(scale) and scale > 0 else 1.0


def spectral_summary(
    data: np.ndarray, sfreq: float, line_freq: float = 50.0, l_freq: float = 1.0, h_freq: float = 70.0
) -> dict[str, float]:
    """How much the display filters can change ``data``.

    Returns ``line_ratio`` (PSD at ``line_freq`` / median PSD 3-10 Hz around it; ~1 means no line noise),
    and the fraction of total power below ``l_freq`` and above ``h_freq``.
    """
    if data.size == 0 or data.shape[-1] < 16:
        return {"line_ratio": float("nan"), "frac_below_l": float("nan"), "frac_above_h": float("nan")}
    f, p = signal.welch(data, sfreq, nperseg=min(data.shape[-1], int(2 * sfreq)), axis=-1)
    pm = p.mean(axis=0) if p.ndim > 1 else p
    total = pm.sum() or 1.0
    near = (np.abs(f - line_freq) > 3) & (np.abs(f - line_freq) < 10)
    line_ratio = pm[np.argmin(np.abs(f - line_freq))] / np.median(pm[near]) if near.any() else float("nan")
    return {
        "line_ratio": float(line_ratio),
        "frac_below_l": float(pm[f < l_freq].sum() / total),
        "frac_above_h": float(pm[f > h_freq].sum() / total),
    }
