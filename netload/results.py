"""The results store: whatever the method, every run leaves the same files in its own folder.

rounds.csv      one line per round (or epoch): losses, seconds, megabytes
households.csv  one line per household with the metrics in kW
model.pt        the weights of the best round
results.json    settings and averages
DONE            the marker, written last: without it the run does not count
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

METRICS = ("loss", "mae", "rmse", "mase", "r2", "peak_error", "forecast-seconds")


def start(folder):
    """Create the folder and remove what an earlier, unfinished run left in it."""
    if not folder:
        raise ValueError("results-dir is empty: start the run with python -m netload.runner")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("rounds.csv", "households.csv", "households_own_model.csv", "model.pt", "results.json", "DONE"):
        (folder / name).unlink(missing_ok=True)
    return folder


def add_row(path, row):
    """Append one line to a CSV file at once, so that the log survives a crash."""
    new = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def averages(rows):
    """Return the mean over the households of every metric."""
    return {metric: float(np.nanmean([row[metric] for row in rows])) for metric in METRICS}


def finish(folder, settings, rows, weights, seconds, store=True, **facts):
    """Store the scores of all households, the model and the averages; the very last action is the marker."""
    for row in rows:
        add_row(folder / "households.csv", row)
    if store:                                            # not for a variant with one model per household
        torch.save(weights, folder / "model.pt")
    summary = {"settings": dict(settings), **facts, "split": rows[0]["split"], "means": averages(rows),
               "weights": sum(values.numel() for values in weights.values()), "seconds": seconds}
    (folder / "results.json").write_text(json.dumps(summary, indent=1))
    (folder / "DONE").touch()
