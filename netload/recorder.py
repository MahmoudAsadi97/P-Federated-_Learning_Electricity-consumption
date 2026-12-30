"""What a container or a Raspberry Pi keeps in its own folder. Nothing in this file is sent.

messages/<run>/   an exact copy of every reply, saved before Flower sends it
log.csv           one line per message: seconds and highest memory
forecast.npz      its own forecasts next to its own readings, for its own page of the dashboard

The folder is named in --node-config. The simulation names none, so there nothing is written.
"""
import os
import time
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord

from netload.config import INPUT_DAYS, QUARTERS
from netload.results import add_row


def record_reply(msg, context, call_next):
    """Let the client app answer and save the complete answer (Flower calls this a mod)."""
    if "local-folder" not in context.node_config:
        return call_next(msg, context)
    start, own = time.perf_counter(), Path(context.node_config["local-folder"])
    folder = own / "messages" / str(msg.metadata.run_id)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{len(list(folder.iterdir())):03d}_{msg.metadata.message_type}"       # 000_query, 001_evaluate, 002_train
    try:
        reply = call_next(msg, context)
    except Exception as error:
        # Flower sends the text of an error to the server, and that text can quote readings: keep it here.
        (folder / f"{name}_error.txt").write_text(repr(error))
        raise RuntimeError("the client failed, the reason is in its own folder") from None
    np.savez(folder / name, **contents(reply))
    add_row(own / "log.csv", {"run": msg.metadata.run_id, "message": name,
                              "seconds": round(time.perf_counter() - start, 2), "memory-mb": round(peak_memory_mb())})
    return reply


def contents(reply):
    """Return everything in a reply as {"record/name": value}."""
    everything = {}
    for record, values in reply.content.items():
        for name, value in values.items():
            everything[f"{record}/{name}"] = value.numpy() if isinstance(values, ArrayRecord) else value
    return everything


def peak_memory_mb():
    """Highest memory of this training process plus that of the two Flower processes above it (Linux only).

    This is an upper bound: memory that the three processes share is counted three times.
    """
    total, process = 0, os.getpid()
    for _ in range(3):
        if process == 0:                               # the first process of a container has no parent
            break
        lines = Path(f"/proc/{process}/status").read_text().splitlines()      # "VmHWM:  1234 kB", "PPid:  56", ...
        status = dict(line.split(":", 1) for line in lines)
        total, process = total + int(status["VmHWM"].split()[0]), int(status["PPid"])
    return total / 1024


@torch.no_grad()
def keep_forecast(model, data, folder):
    """Save the forecast, the 7-day median and the actual load in kW of every scored day."""
    week = data["inputs"][:, :INPUT_DAYS * QUARTERS].view(-1, INPUT_DAYS, QUARTERS)
    scaled = {"actual": data["targets"], "forecast": model(data["inputs"]), "naive": week.median(dim=1).values}
    np.savez(Path(folder) / "forecast.npz", dates=data["dates"],
             **{name: (values * data["scale"]).numpy() for name, values in scaled.items()})
