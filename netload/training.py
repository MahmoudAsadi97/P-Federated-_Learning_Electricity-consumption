"""One loader, one training function and one score for every variant: Flower, gossip, local-only, centralised."""
import time
from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import l1_loss

from netload.evaluate import score, seasonal_error
from netload.models import make_model
from netload.store import load_household
from netload.windows import day_table, make_windows

torch.set_num_threads(1)          # the models are small: more threads only make them slower


@lru_cache(maxsize=None)          # every process reads and cuts a household only once
def load_samples(file, split, open_test=False):
    """Read one household file and return the samples of one split as tensors, divided by their own scale."""
    home = load_household(file)
    days, table = day_table(home["day"], home["quarter"], home["net_kw"])
    data = make_windows(days, table, split, open_test)
    inputs = np.hstack([data["x"] / data["scale"], data["calendar"]])
    return {"meter": home["meter"], "inputs": torch.from_numpy(inputs),
            "targets": torch.from_numpy(data["y"] / data["scale"]), "scale": torch.from_numpy(data["scale"]),
            "divisor": seasonal_error(days, table), "dates": data["dates"]}


def new_model(settings):
    """Return the model of a run; the same seed gives the same first weights in every variant."""
    torch.manual_seed(settings["seed"])
    return make_model(settings["model"])


def shared_model(settings):
    """Return the shared model that an earlier run has stored."""
    model = new_model(settings)
    model.load_state_dict(torch.load(settings["shared-model"], weights_only=True))
    return model


def copy_weights(model):
    """Return a copy of the weights that later training does not change."""
    return {name: values.clone() for name, values in model.state_dict().items()}


def megabytes(weights):
    """Size of one model on the network."""
    return sum(values.numel() * values.element_size() for values in weights.values()) / 1e6


def shuffler(seed, server_round, meter):
    """Random generator for the order of the training days, fixed by seed, round and household."""
    number = np.random.SeedSequence([seed, server_round, meter]).generate_state(1)[0]
    return torch.Generator().manual_seed(int(number))


def train(model, data, settings, generator, epochs=1):
    """THE training function: `epochs` passes over the training days with L1 loss; returns the mean loss."""
    if settings["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning-rate"])
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning-rate"], momentum=0.9)
    losses = []
    for _ in range(epochs):
        for batch in torch.randperm(len(data["inputs"]), generator=generator).split(settings["batch-size"]):
            loss = l1_loss(model(data["inputs"][batch]), data["targets"][batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return sum(losses) / len(losses)


@torch.no_grad()
def mean_loss(model, data):
    """L1 loss on scaled values: the validation loss that chooses rounds and epochs."""
    return l1_loss(model(data["inputs"]), data["targets"]).item()


def best_epoch(losses):
    """Number of the epoch with the lowest validation loss; an epoch that exploded (NaN) never wins."""
    return int(np.nanargmin(losses))


def train_until_best(model, training, validation, settings, meter=0):
    """Train with early stopping; leave the best weights in the model and return the validation losses.

    losses[0] belongs to the untouched model, so 'no training at all' is an allowed outcome.
    """
    losses, best = [mean_loss(model, validation)], copy_weights(model)
    for epoch in range(1, settings["max-epochs"] + 1):
        train(model, training, settings, shuffler(settings["seed"], epoch, meter))
        losses.append(mean_loss(model, validation))
        if losses[-1] < min(losses[:-1]):
            best = copy_weights(model)
        elif epoch - best_epoch(losses) >= settings["patience"]:
            break
    model.load_state_dict(best)
    return losses


@torch.no_grad()
def score_model(model, data):
    """Return one row of results for one household: scaled loss, five metrics in kW, seconds for one forecast."""
    forecast = model(data["inputs"])
    start = time.perf_counter()
    model(data["inputs"][:1])                            # one day alone, as in real use: all days at once look faster
    seconds = time.perf_counter() - start
    actual_kw, forecast_kw = (data["targets"] * data["scale"]).numpy(), (forecast * data["scale"]).numpy()
    return {"household": data["meter"], "num-examples": len(forecast),
            "loss": l1_loss(forecast, data["targets"]).item(),
            **score(actual_kw, forecast_kw, data["divisor"]), "forecast-seconds": seconds}
