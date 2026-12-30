"""The Belgian calendar of 2024 in the order the Fluvius files use."""
import numpy as np
import pandas as pd


def file_labels():
    """Return the 35,136 local clock times, sorted: the repeated autumn hour appears as pairs."""
    ticks = pd.date_range("2024-01-01", "2025-01-01", freq="15min",
                          tz="Europe/Brussels", inclusive="left")
    return ticks.tz_localize(None).sort_values()


def as_text(labels):
    """Write the labels as in the CSV; the Z there does NOT mean UTC."""
    return labels.strftime("%Y-%m-%dT%H:%M:%S.000Z").to_numpy()


def day_and_quarter(labels):
    """Return the local date and the quarter-hour number 0-95 of every reading."""
    day = labels.to_numpy().astype("datetime64[D]")
    quarter = (labels.hour * 4 + labels.minute // 15).to_numpy().astype(np.uint8)
    return day, quarter
