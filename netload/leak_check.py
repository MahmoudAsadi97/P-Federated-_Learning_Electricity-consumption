"""Data-locality test: did only model weights and summary numbers leave the clients, and no readings?

python -m netload.leak_check              check the newest run in out/
python -m netload.leak_check <run>        check an older one: a folder name in out/<household>/messages

It looks for 8 or more readings in a row that were copied, also when they are scaled or have the other sign, and for one
single reading that is sent unchanged in the place of a number. It skips 8 readings with fewer than 4 different values,
because a flat piece proves nothing. So it does not find readings of hours in which the load hardly changes. It also
does not find a single reading that was scaled, readings in another order, their differences, readings plus a constant
or readings added to real weights, and it says nothing about what somebody could work out from the weights themselves.
"""
import sys
from pathlib import Path

import numpy as np

from netload.config import PROCESSED, ROOT
from netload.models import make_model
from netload.store import load_household

RUN_LENGTH = 8             # this many neighbouring values must agree before it counts as a copy
NUMBERS = {"household", "num-examples", "train-loss", "train-seconds",
           "loss", "mae", "rmse", "mase", "r2", "peak_error", "forecast-seconds"}


def whitelist():
    """Name and shape of everything that may leave: the arrays of the four models, and single numbers."""
    arrays = {(f"arrays/{name}", tuple(values.shape))
              for model in ("linear", "mlp", "cnn", "gru") for name, values in make_model(model).state_dict().items()}
    return arrays | {(f"metrics/{name}", ()) for name in NUMBERS}


def fingerprints(values):
    """Divide every 8 neighbouring values by the largest size among them: a copy at another scale looks the same."""
    values = np.asarray(values).ravel()
    if values.dtype.kind not in "iuf":                 # text: the whitelist refuses it
        return set()
    values = values[np.isfinite(values)].astype(np.float64)
    if len(values) < RUN_LENGTH:
        return set()
    pieces = np.lib.stride_tricks.sliding_window_view(values, RUN_LENGTH)
    largest = np.abs(pieces).max(axis=1, keepdims=True)
    largest = np.where(largest == 0, 1, largest)       # 8 zeros: do not divide by 0
    rounded = np.round(1000 * pieces / largest).astype(int)
    return {tuple(piece) for piece in rounded.tolist() if len(set(piece)) >= 4}     # a flat piece proves nothing


def newest_run(out):
    """Return the number of the run that wrote messages last."""
    folders = list(Path(out).glob("*/messages/*"))
    if not folders:
        sys.exit(f"no recorded messages in {out}")
    return max(folders, key=lambda folder: folder.stat().st_mtime).name


def check(out, run, households=PROCESSED / "households"):
    """Compare all messages of a run with the whitelist and with the client's own readings.

    Returns {household: number of messages} and a list of problems.
    """
    allowed, numbers, problems = whitelist(), {}, []
    for folder in sorted(Path(out).glob(f"*/messages/{run}")):
        household = folder.parts[-3]
        numbers[household] = len(list(folder.glob("*.npz")))
        net_kw = load_household(Path(households) / f"{household}.npz")["net_kw"]
        readings = fingerprints(net_kw) | fingerprints(-net_kw)
        for file in sorted(folder.glob("*.npz")):
            with np.load(file) as message:
                for name, values in message.items():
                    if (name, values.shape) not in allowed:
                        problems.append(f"household {household}, {file.stem}: {name} {values.shape} is not allowed")
                    if fingerprints(values) & readings:
                        problems.append(f"household {household}, {file.stem}: {name} contains readings")
                    if values.shape == () and values.dtype.kind == "f" and (net_kw == values).any():
                        problems.append(f"household {household}, {file.stem}: {name} is a reading")
    return numbers, problems


if __name__ == "__main__":
    run_number = sys.argv[1] if len(sys.argv) > 1 else newest_run(ROOT / "out")
    counts, found = check(ROOT / "out", run_number)
    print(f"run {run_number}: {sum(counts.values())} messages checked, {len(found)} problems", *found, sep="\n")
    print("messages per household (equal, unless a client dropped out):", counts)
    sys.exit(1 if found or not sum(counts.values()) else 0)
