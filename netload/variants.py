"""The variants without a server: local-only, centralised, fine-tuning of a stored shared model, and new households.

python -m netload.variants results/exp1/local_s1       (the runner starts this; settings.json is in the folder)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from netload import results
from netload.config import SPLIT
from netload.evaluate import choose_and_score
from netload.store import household_files
from netload.training import (best_epoch, load_samples, new_model, score_model, shared_model, shuffler, train,
                              train_until_best)


def pooled(files, split):
    """Put the samples of all households below each other: the data of the centralised model."""
    parts = [load_samples(file, split) for file in files]
    return {name: torch.cat([part[name] for part in parts]) for name in ("inputs", "targets")}


def centralised_model(files, settings, folder, choose):
    """Train one model on the pooled data and log every epoch."""
    model = new_model(settings)
    losses = train_until_best(model, pooled(files, "train"), pooled(files, choose), settings)
    for epoch, loss in enumerate(losses):
        results.add_row(folder / "rounds.csv", {"round": epoch, "val-loss": loss})
    return model, losses


def model_to_tune(settings):
    """The shared model; with finetune-layers = output everything below the output layer is frozen."""
    model = shared_model(settings)
    if settings["finetune-layers"] == "output":
        model.body.requires_grad_(False)
    return model


def personal_model(file, settings, choose):
    """Train on one household only: from new weights (local) or from the shared model (finetune)."""
    model = model_to_tune(settings) if settings["method"] == "finetune" else new_model(settings)
    training, validation = load_samples(file, "train"), load_samples(file, choose)
    return model, train_until_best(model, training, validation, settings, training["meter"])


def last_weeks(file, weeks, before):
    """Samples whose target day and 7 input days all lie in the last `weeks` weeks before the date `before`."""
    parts = [load_samples(file, split) for split in ("train", "validation")]
    dates, before = np.concatenate([part["dates"] for part in parts]), np.datetime64(before)
    keep = (dates >= before - np.timedelta64(7 * (weeks - 1), "D")) & (dates < before)
    rows = torch.from_numpy(keep)
    samples = {name: torch.cat([part[name] for part in parts])[rows] for name in ("inputs", "targets")}
    return {"dates": dates[keep], **samples}


def newcomer_model(file, settings, before):
    """Experiment 3: fine-tune the shared model on a few weeks of own data, always the same number of epochs."""
    model, data = model_to_tune(settings), last_weeks(file, settings["weeks"], before)
    meter, samples = load_samples(file, "train")["meter"], len(data["inputs"])
    for epoch in range(1, settings["newcomer-epochs"] + 1):
        if samples:                                      # 1 week gives no sample: the shared model stays as it is
            train(model, data, settings, shuffler(settings["seed"], epoch, meter))
    return model, samples


def main(folder):
    """Train the variant and score it on every household."""
    settings = json.loads((Path(folder) / "settings.json").read_text())
    (choose, score), folder = choose_and_score(settings), results.start(folder)
    method, files = settings["method"], household_files(settings["role"], settings["data-dir"])[:settings["clients"]]
    start, rows = time.time(), []
    if method == "newcomer" and score == "report":
        score = "validation"                             # nothing is chosen in such a run: score all validation days
    if method == "centralised":
        model, losses = centralised_model(files, settings, folder, choose)
    for file in files:
        if method == "newcomer":
            model, samples = newcomer_model(file, settings, before=SPLIT[score][0])
            facts = {"samples": samples}
        else:
            if method != "centralised":
                model, losses = personal_model(file, settings, choose)
            facts = {"best-epoch": best_epoch(losses)}
        scores = score_model(model, load_samples(file, score, settings["test-period-open"]))
        rows.append({"split": score, **facts, **scores})
    results.finish(folder, settings, rows, model.state_dict(), time.time() - start, store=method == "centralised")


if __name__ == "__main__":
    main(sys.argv[1])
