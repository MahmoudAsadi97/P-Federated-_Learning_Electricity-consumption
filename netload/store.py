"""One file per household; the simulation, the containers and the Pis use this loader (numpy only)."""
import csv
from pathlib import Path

import numpy as np

from netload.config import DATA, GROUPS


def save_household(path, meter, group, day, quarter, net_kw):
    """Write one household with the date and quarter-hour label of every reading."""
    np.savez_compressed(path, meter=meter, group=group, day=day, quarter=quarter, net_kw=net_kw)


def load_household(path):
    """Read one household file into a plain dictionary."""
    try:
        with np.load(path) as file:
            return {"meter": int(file["meter"]), "group": str(file["group"]),
                    "day": file["day"], "quarter": file["quarter"], "net_kw": file["net_kw"]}
    except FileNotFoundError:
        raise                                           # this message has the name of the file already
    except Exception as problem:
        raise ValueError(f"{path} is damaged: make it again with 'python -m netload.export'") from problem


def household_files(role, data=DATA):
    """List the files of one role: the first household of each type, then the second of each type, and so on.

    So the first 8 cover all 8 types, and the first 80 of the federation are 10 per type.
    """
    with open(Path(data) / "households.csv", newline="") as file:
        meters = [row["meter"] for row in csv.DictReader(file) if row["role"] == role]
    per_type = len(meters) // len(GROUPS)               # households.csv is sorted by type
    mixed = []
    for place in range(per_type):
        mixed += meters[place::per_type]                # the household at this place in every type
    return [str(Path(data) / "processed/households" / f"{meter}.npz") for meter in mixed]
