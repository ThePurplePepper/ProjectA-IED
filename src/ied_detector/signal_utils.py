"""Display-only signal conditioning: filtering and bipolar re-referencing."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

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


def is_within_shaft_bipolar(name: str) -> bool:
    """Whether a bipolar channel joins two contacts on the same electrode."""
    parts = bipolar_parts(name)
    return parts is not None and split_contact(parts[0])[0] == split_contact(parts[1])[0]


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


@dataclass
class ChannelSelection:
    channels: list[str]
    status: str
    message: str
    usable_mapping: bool


def _pair_key(parts: tuple[str, str]) -> frozenset[str]:
    return frozenset(parts)


def _ordered_unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    return [item for item in items if not (item in seen or seen.add(item))]


def select_event_neighborhood(
    event_channels: list[str] | tuple[str, ...] | set[str] | None,
    full_montage: list[str],
    operator_selection: list[str],
    montage_type: str = "monopolar",
    neighborhood_size: int = 1,
    *,
    computed_bipolar: bool = False,
) -> ChannelSelection:
    """Select event-focused traces while preserving the operator's existing filters.

    Returns a fallback to ``operator_selection`` when event channels provide no usable mapping.
    """
    event_names = _ordered_unique([str(ch) for ch in (event_channels or []) if str(ch).strip()])
    selected = _ordered_unique([str(ch) for ch in operator_selection if str(ch) in set(full_montage)])
    size = max(0, int(neighborhood_size))

    if not event_names:
        return ChannelSelection(
            selected,
            "no_event_channels",
            "This event has no usable channel information. Showing all selected channels.",
            False,
        )

    selected_set = set(selected)
    full_set = set(full_montage)

    if montage_type.lower() == "bipolar":
        if computed_bipolar:
            pair_items = [(a, b) for a, b in bipolar_pairs(full_montage)]
            pair_names = [f"{a}-{b}" for a, b in pair_items]
        else:
            pair_items = []
            pair_names = []
            for name in full_montage:
                parts = bipolar_parts(name)
                if parts is not None:
                    pair_items.append(parts)
                    pair_names.append(name)

        if not pair_items:
            return ChannelSelection(
                selected,
                "unmatched",
                "No valid bipolar pairs are available in the current montage. Showing all selected channels.",
                False,
            )

        ordered_pairs: list[tuple[str, str, str]] = []
        for name, parts in zip(pair_names, pair_items):
            ordered_pairs.append((name, parts[0], parts[1]))

        def pair_sort_key(item: tuple[str, str, str]) -> tuple[str, int, int]:
            name, a, b = item
            shaft_a, num_a = split_contact(a)
            shaft_b, num_b = split_contact(b)
            shaft = shaft_a if shaft_a == shaft_b else shaft_of(name)
            nums = [n for n in (num_a, num_b) if n is not None]
            return (shaft, min(nums) if nums else 10**9, pair_names.index(name))

        # Preserve pair construction order, while sorting each probe's derivations by contact position.
        grouped: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        unnumbered: list[tuple[str, str, str]] = []
        for item in ordered_pairs:
            shaft = split_contact(item[1])[0]
            if split_contact(item[1])[1] is None or split_contact(item[2])[1] is None:
                unnumbered.append(item)
            else:
                grouped[shaft].append(item)

        full_pairs: list[tuple[str, str, str]] = []
        for shaft in dict.fromkeys(split_contact(item[1])[0] for item in ordered_pairs):
            if shaft:
                full_pairs.extend(sorted(grouped[shaft], key=lambda item: (
                    min(split_contact(item[1])[1], split_contact(item[2])[1])
                )))
        full_pairs.extend(unnumbered)

        if computed_bipolar:
            selected_pair_names = set(
                name for name, a, b in full_pairs
                if a in selected_set and b in selected_set
            )
        else:
            selected_pair_names = set(name for name in selected if name in set(pair_names))

        selected_pair_names = set(selected_pair_names)
        seed_indexes: list[int] = []
        usable = False
        for event_name in event_names:
            event_parts = bipolar_parts(event_name)
            exact = next(
                (i for i, (name, a, b) in enumerate(full_pairs)
                 if event_name == name or (event_parts is not None and _pair_key((a, b)) == _pair_key(event_parts))),
                None,
            )
            if exact is not None:
                usable = True
                seed_indexes.append(exact)
                continue

            event_contact_names: list[str] = []
            if event_parts is not None:
                event_contact_names.extend(event_parts)
            else:
                shaft, number = split_contact(event_name)
                if number is not None:
                    event_contact_names.append(event_name)

            for i, (name, a, b) in enumerate(full_pairs):
                if event_name in (a, b) or any(contact in (a, b) for contact in event_contact_names):
                    usable = True
                    seed_indexes.append(i)

            if event_name in full_set:
                usable = True

        if not usable:
            return ChannelSelection(
                selected,
                "unmatched",
                "None of the event channels could be mapped to the current bipolar montage. "
                "Showing all selected channels.",
                False,
            )

        chosen_names: set[str] = set()
        for seed in seed_indexes:
            lo = max(0, seed - size)
            hi = min(len(full_pairs), seed + size + 1)
            for name, _a, _b in full_pairs[lo:hi]:
                if name in selected_pair_names:
                    chosen_names.add(name)

        if not chosen_names:
            return ChannelSelection(
                [],
                "filter_excluded",
                "The event channels or resulting bipolar traces are excluded by the current filters. "
                "Change filters or switch to All selected channels.",
                True,
            )

        chosen_set = set(chosen_names)
        if computed_bipolar:
            result = [name for name, _a, _b in full_pairs if name in chosen_set]
        else:
            result = [name for name in selected if name in chosen_set]
            # Precomputed montages may expose a pair even if operator selection was supplied in pair order.
            if not result:
                result = [name for name in operator_selection if name in chosen_set]
        return ChannelSelection(
            _ordered_unique(result),
            "ok",
            "",
            True,
        )

    # Monopolar: map event contacts to the full ordered contact list on the same probe.
    full_contacts = [name for name in full_montage if not is_bipolar_name(name)]
    selected_set = set(selected)
    usable = False
    chosen: set[str] = set()

    for event_name in event_names:
        event_parts = bipolar_parts(event_name)
        event_contacts = list(event_parts) if event_parts is not None else [event_name]
        matched_any_for_event = False

        for contact in event_contacts:
            shaft, number = split_contact(contact)
            if number is None:
                if contact in full_set:
                    usable = True
                    matched_any_for_event = True
                    if contact in selected_set:
                        chosen.add(contact)
                continue

            on_probe = [
                name for name in full_contacts
                if (contact_shaft := split_contact(name)[0]) == shaft
                and split_contact(name)[1] is not None
            ]
            on_probe.sort(key=lambda name: (split_contact(name)[1], full_contacts.index(name)))
            positions = [i for i, name in enumerate(on_probe) if split_contact(name)[1] == number]
            if not positions:
                continue

            usable = True
            matched_any_for_event = True
            for pos in positions:
                lo = max(0, pos - size)
                hi = min(len(on_probe), pos + size + 1)
                chosen.update(on_probe[lo:hi])

        if not matched_any_for_event and event_name in full_set:
            usable = True
            if event_name in selected_set:
                chosen.add(event_name)

    if not usable:
        return ChannelSelection(
            selected,
            "unmatched",
            "None of the event channels could be mapped to the current montage. Showing all selected channels.",
            False,
        )

    chosen_set = chosen & selected_set
    if not chosen_set:
        return ChannelSelection(
            [],
            "filter_excluded",
            "The event channels or resulting traces are excluded by the current filters. "
            "Change filters or switch to All selected channels.",
            True,
        )

    return ChannelSelection(
        [name for name in selected if name in chosen_set],
        "ok",
        "",
        True,
    )


def select_display_channels(
    event_channels: list[str] | tuple[str, ...] | set[str] | None,
    full_montage: list[str],
    operator_selection: list[str],
    montage_type: str = "monopolar",
    neighborhood_size: int = 1,
    *,
    computed_bipolar: bool = False,
) -> list[str]:
    """Compatibility helper returning only the resolved display-channel names."""
    return select_event_neighborhood(
        event_channels,
        full_montage,
        operator_selection,
        montage_type,
        neighborhood_size,
        computed_bipolar=computed_bipolar,
    ).channels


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
