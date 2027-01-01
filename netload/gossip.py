"""Gossip and hybrid gossip-FedAvg in plain PyTorch, with the same training function as the Flower client.

python -m netload.gossip results/exp1/gossip_s1        (the runner starts this; settings.json is in the folder)

In every round each node trains on its own household and then averages its model with one random peer.
hybrid        the same, plus an average over all nodes after every 10th round
fedavg-plain  an average over all nodes after every round: a check of the Flower app, it must give the same losses
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from netload import results
from netload.evaluate import choose_and_score
from netload.store import household_files
from netload.training import copy_weights, load_samples, mean_loss, megabytes, new_model, score_model, shuffler, train


def average(models):
    """Return the mean of several models, layer by layer."""
    return {name: torch.stack([model[name] for model in models]).mean(dim=0) for name in models[0]}


def draw_pairs(nodes, seed, server_round):
    """Pair the nodes at random, new in every round; with an odd number one node has no peer this time."""
    order = np.random.default_rng([seed, server_round]).permutation(nodes)
    return list(zip(order[0::2], order[1::2]))


def merge_pairs(models, pairs):
    """Both nodes of a pair continue with the average of their two models."""
    merged = list(models)
    for one, other in pairs:
        merged[one] = merged[other] = average([models[one], models[other]])
    return merged


def merge(models, settings, server_round):
    """Merge after one round of training; return the new models and how many models travelled."""
    nodes, method, transfers = len(models), settings["method"], 0
    if method in ("gossip", "hybrid"):
        pairs = draw_pairs(nodes, settings["seed"], server_round)
        models = merge_pairs(models, pairs)
        transfers += 2 * len(pairs)                      # each node of a pair sends its model to the other
    if method == "fedavg-plain" or (method == "hybrid" and server_round % settings["average-every"] == 0):
        models = [average(models)] * nodes               # the same average for all; training works on a copy of it
        transfers += 2 * nodes                           # every model goes to the server, the average comes back
    return models, transfers


def main(folder):
    """Run all rounds; the round is chosen on the validation loss of the average of all node models."""
    settings = json.loads((Path(folder) / "settings.json").read_text())
    (choose, score), folder, begin = choose_and_score(settings), results.start(folder), time.time()
    files = household_files(settings["role"], settings["data-dir"])[:settings["clients"]]
    training = [load_samples(file, "train") for file in files]
    validation = [load_samples(file, choose) for file in files]
    model = new_model(settings)
    models, model_mb = [copy_weights(model)] * len(files), megabytes(model.state_dict())

    def loss_of(weights, data):
        """Validation loss of one model on one household."""
        model.load_state_dict(weights)
        return mean_loss(model, data)

    best = best_own = {"val-loss": float("inf"), "own-val-loss": float("inf")}
    for server_round in range(settings["num-server-rounds"] + 1):
        start, transfers = time.time(), 0
        if server_round > 0:                             # round 0 only scores the start, the smoothed median
            for node, data in enumerate(training):
                model.load_state_dict(models[node])
                order = shuffler(settings["seed"], server_round, data["meter"])
                train(model, data, settings, order, settings["local-epochs"])
                models[node] = copy_weights(model)
            models, transfers = merge(models, settings, server_round)
        shared = average(models)                         # only for the score: no node of a gossip network has it
        row = {"round": server_round, "val-loss": np.mean([loss_of(shared, data) for data in validation]),
               "own-val-loss": np.mean([loss_of(own, data) for own, data in zip(models, validation)]),
               "megabytes": transfers * model_mb, "seconds": time.time() - start}
        results.add_row(folder / "rounds.csv", row)
        if not np.isfinite(row["val-loss"]):             # training exploded: the best round before this one counts
            print("the validation loss is not a number any more: stop here, try a lower learning rate")
            break
        if row["val-loss"] < best["val-loss"]:
            best, best_shared = row, shared
        if row["own-val-loss"] < best_own["own-val-loss"]:            # the nodes' own models have their own best round
            best_own, best_models = row, list(models)

    rows, own_rows = [], []
    for file, own in zip(files, best_models):
        data = load_samples(file, score, settings["test-period-open"])
        for weights, table in ((best_shared, rows), (own, own_rows)):
            model.load_state_dict(weights)
            table.append({"split": score, **score_model(model, data)})
    if settings["method"] != "fedavg-plain":             # second figure: every node with its own model; after an
        for row in own_rows:                             # average over all nodes that is the shared model again
            results.add_row(folder / "households_own_model.csv", row)
    results.finish(folder, settings, rows, best_shared, time.time() - begin, best=best, best_own=best_own)


if __name__ == "__main__":
    main(sys.argv[1])
