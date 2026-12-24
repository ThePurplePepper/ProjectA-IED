"""Within-shaft contact adjacency for spatial models.

A channel's neighbours are the channels physically next to it on the same electrode shaft, in
contact-number order (index 0 = lower contact number, index 1 = higher). Position in the channel
list is never used.

* **Monopolar contacts** (``LA3``) neighbour ``LA2`` and ``LA4`` only if those contacts are present;
  a missing contact is a gap, not an adjacency.
* **Within-shaft bipolar derivations** (``LA2-LA3``, stored or computed) neighbour the derivations
  that share one of their contacts (``LA1-LA2`` and ``LA3-LA4``). A derivation that spans a missing
  contact (``RA1-RA3``) is itself a real signal and neighbours ``RA3-RA4`` through the shared ``RA3``.
* Monopolar contacts and bipolar derivations are separate groups even on the same shaft, so stored
  derivations alongside their contacts are not mixed.
* **Unmapped** channels get no neighbours and are reported rather than guessed: names without a
  contact number, cross-shaft derivations (``LA1-RA1``), duplicated names, and derivations whose
  neighbour would be ambiguous (e.g. both ``LA1-LA2`` and ``LA1-LA3`` present).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ied_detector.signal_utils import bipolar_parts, split_contact

NO_NEIGHBOR = -1


@dataclass
class ChannelLayout:
    neighbors: np.ndarray  # (n_channels, 2) int64: [lower, higher] neighbour index or NO_NEIGHBOR
    groups: list[str | None]  # "LA" / "LA:bipolar", None when unmapped
    unmapped: list[str] = field(default_factory=list)


def _contact(name: str) -> tuple[str, int] | None:
    shaft, num = split_contact(name)
    if num is None or not any(c.isalpha() for c in shaft):
        return None
    return shaft, num


def channel_layout(ch_names: Sequence[str]) -> ChannelLayout:
    names = [str(n) for n in ch_names]
    n = len(names)
    neighbors = np.full((n, 2), NO_NEIGHBOR, dtype=np.int64)
    groups: list[str | None] = [None] * n
    counts = Counter(names)
    unmapped: set[int] = {i for i, name in enumerate(names) if counts[name] > 1}

    mono: dict[tuple[str, int], int] = {}
    bip: dict[int, tuple[str, int, int]] = {}
    for i, name in enumerate(names):
        if i in unmapped:
            continue
        parts = bipolar_parts(name)
        if parts is None:
            contact = _contact(name)
            if contact is None:
                unmapped.add(i)
            else:
                mono[contact] = i
                groups[i] = contact[0]
            continue
        a, b = _contact(parts[0]), _contact(parts[1])
        if a is None or b is None or a[0] != b[0] or a[1] == b[1]:
            unmapped.add(i)
            continue
        bip[i] = (a[0], min(a[1], b[1]), max(a[1], b[1]))

    for (shaft, num), i in mono.items():
        neighbors[i] = mono.get((shaft, num - 1), NO_NEIGHBOR), mono.get((shaft, num + 1), NO_NEIGHBOR)

    by_lo: dict[tuple[str, int], list[int]] = defaultdict(list)
    by_hi: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, (shaft, lo, hi) in bip.items():
        by_lo[(shaft, lo)].append(i)
        by_hi[(shaft, hi)].append(i)
    ambiguous = {i for d in (by_lo, by_hi) for idx in d.values() if len(idx) > 1 for i in idx}
    for i, (shaft, lo, hi) in bip.items():
        if i in ambiguous:
            unmapped.add(i)
            continue
        groups[i] = f"{shaft}:bipolar"
        for side, cands in ((0, by_hi.get((shaft, lo), [])), (1, by_lo.get((shaft, hi), []))):
            if len(cands) == 1 and cands[0] not in ambiguous:
                neighbors[i, side] = cands[0]
    return ChannelLayout(neighbors, groups, [names[i] for i in sorted(unmapped)])
