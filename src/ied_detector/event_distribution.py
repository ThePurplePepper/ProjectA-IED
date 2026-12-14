"""Counts of candidate events associated with each electrode contact or bipolar pair."""

import pandas as pd

from ied_detector.signal_utils import bipolar_parts, split_contact


def event_location_counts(candidates: pd.DataFrame) -> pd.DataFrame:
    """Count each event once per named channel, not once per constituent bipolar contact."""
    columns = ["electrode", "contact", "channel", "events"]
    if candidates.empty:
        return pd.DataFrame(columns=columns)

    associations = candidates[["event_id", "channels"]].explode("channels").dropna(subset=["channels"])
    associations = associations[associations["channels"].str.strip() != ""]
    associations = associations.drop_duplicates(["event_id", "channels"])
    counts = associations.groupby("channels", sort=False).size()
    rows = []
    for channel, count in counts.items():
        parts = bipolar_parts(channel)
        if parts:
            (shaft, number), (other_shaft, other_number) = map(split_contact, parts)
            electrode = shaft if shaft == other_shaft else "Cross-electrode"
            contact = f"{number}-{other_number}" if shaft == other_shaft else channel
        else:
            shaft, number = split_contact(channel)
            electrode = shaft if shaft and number is not None else "Unmapped"
            contact = str(number) if electrode != "Unmapped" else channel
        rows.append(dict(electrode=electrode, contact=contact, channel=channel, events=int(count)))
    return pd.DataFrame(rows, columns=columns)
