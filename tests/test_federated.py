"""FedAvg: averaging, order of the clients, failures, the closed test period and the two ways to find a file."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, RecordDict

from fake_grid import FakeGrid
from netload import client_app, gossip, server_app, variants
from netload.client_app import own_file
from netload.store import household_files
from netload.strategy import SeededFedAvg
from netload.training import load_samples, megabytes, new_model, score_model, shuffler, train


def losses(folder):
    """Read the validation loss of every round."""
    with open(Path(folder) / "rounds.csv", newline="") as file:
        return [float(row["val-loss"]) for row in csv.DictReader(file)]


def run_server(settings, **grid):
    """Run the real server app with the real client app on the fake network."""
    context = Context(run_id=1, node_id=1, node_config={}, state=RecordDict(), run_config=settings)
    server_app.main(FakeGrid(settings, **grid), context)
    return losses(settings["results-dir"])


def run_plain(settings, method):
    """Run gossip.py in the same way as the runner does."""
    folder = Path(settings["results-dir"]).with_name(method)
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps({**settings, "method": method}))
    gossip.main(folder)
    return losses(folder)


def test_one_round_is_the_weighted_average_computed_by_hand(settings):
    settings = {**settings, "local-epochs": 2}           # not 1: the client has to use this setting
    strategy, grid = SeededFedAvg(settings), FakeGrid(settings, seed=1)
    messages = strategy.configure_train(1, ArrayRecord(new_model(settings).state_dict()), ConfigRecord(), grid)
    replies = grid.send_and_receive(messages, timeout=settings["round-timeout"])
    averaged, metrics = strategy.aggregate_train(1, strategy.check(messages, replies))

    weights, days, train_losses = [], [], []
    for file in household_files("federation", settings["data-dir"]):
        data, model = load_samples(file, "train"), new_model(settings)
        train_losses.append(train(model, data, settings, shuffler(settings["seed"], 1, data["meter"]), epochs=2))
        weights.append(model.output.weight.detach().numpy())
        days.append(len(data["targets"]))
    assert len(set(days)) == 8                                       # every household counts differently
    by_hand = sum(w * n for w, n in zip(weights, days)) / sum(days)
    result = averaged["output.weight"].numpy()
    assert np.allclose(result, by_hand, atol=1e-7) and np.abs(by_hand).max() > 1e-4
    assert not np.allclose(result, np.mean(weights, axis=0), atol=1e-7)       # an average without weights differs
    assert metrics["train-loss"] == pytest.approx(np.average(train_losses, weights=days))


def test_same_seed_gives_the_same_households_in_the_same_order(settings):
    def drawn(seed, server_round, network):
        strategy, grid = SeededFedAvg({**settings, "seed": seed, "participation": 0.5}), FakeGrid(settings, network)
        messages = strategy.configure_train(server_round, ArrayRecord(), ConfigRecord(), grid)
        return [strategy.household_of[message.metadata.dst_node_id] for message in messages]

    assert len(set(drawn(1, 1, network=1))) == 4
    assert drawn(1, 1, network=1) == drawn(1, 1, network=2)          # other node ids, same households
    assert drawn(1, 1, network=1) != drawn(1, 2, network=1)
    assert drawn(1, 1, network=1) != drawn(2, 1, network=1)


def test_plain_fedavg_gives_the_same_losses_as_the_flower_app(settings):
    settings = {**settings, "clients": 1}                # one household: here plain FedAvg needs no weights
    flower, plain = run_server(settings, seed=1), run_plain(settings, "fedavg-plain")
    assert len(plain) == 3 and plain[0] != plain[2] and np.allclose(plain, flower, rtol=1e-6)


@pytest.mark.parametrize("method, models", [("fedavg", 16), ("fedavg-plain", 16), ("gossip", 8)])
def test_the_megabytes_and_the_seconds_of_a_round(method, models, settings):
    """8 households: with a server every model goes out and comes back; in gossip every node sends its model once."""
    folder = Path(settings["results-dir"])
    if method == "fedavg":
        run_server(settings, seed=1)
    else:
        run_plain(settings, method)
        folder = folder.with_name(method)
    rounds, one_model = pd.read_csv(folder / "rounds.csv"), megabytes(new_model(settings).state_dict())
    assert rounds.megabytes.tolist() == pytest.approx([0, models * one_model, models * one_model])
    assert rounds.seconds.between(0, 600).all()
    assert (folder / "households_own_model.csv").exists() == (method == "gossip")      # FedAvg has one model for all
    if method == "fedavg":
        assert rounds["evaluation-megabytes"].tolist() == pytest.approx([8 * one_model] * 3)           # counted apart
        assert rounds["train-seconds"][1:].between(0, 600).all()


def test_the_best_round_is_kept_and_not_the_last_one(settings):
    settings = {**settings, "learning-rate": 1000.0}     # far too large: every round makes it worse
    folder = Path(settings["results-dir"])
    for rounds in (run_server(settings, seed=1), run_plain(settings, "gossip")):
        assert rounds[0] < rounds[1]
    for results in (folder, folder.with_name("gossip")):
        assert json.loads((results / "results.json").read_text())["best"]["round"] == 0
        assert not torch.load(results / "model.pt")["output.weight"].any()          # all 0: the model of round 0
        assert (results / "DONE").exists()


def test_an_exploded_training_ends_early_and_the_best_round_before_it_counts(settings):
    settings = {**settings, "learning-rate": 1e30, "num-server-rounds": 5}
    folder = Path(settings["results-dir"])
    for rounds, results in ((run_server(settings, seed=1), folder),
                            (run_plain(settings, "gossip"), folder.with_name("gossip"))):
        assert len(rounds) < 6 and not np.isfinite(rounds[-1])
        summary = json.loads((results / "results.json").read_text())
        assert summary["best"]["round"] == 0 and np.isfinite(summary["means"]["mae"])


@pytest.mark.parametrize("failure", [{"broken": 3}, {"silent": 3}])          # an error message, or no answer at all
def test_a_failed_client_stops_an_experiment_but_not_a_demo(settings, failure):
    done = Path(settings["results-dir"]) / "DONE"
    with pytest.raises(RuntimeError, match="1 of 8 clients failed"):
        run_server(settings, seed=1, **failure)
    assert not done.exists()
    assert len(run_server({**settings, "demo": True}, seed=1, **failure)) == 3 and done.exists()


def test_a_round_without_all_clients_is_never_the_best_one(settings, monkeypatch):
    """Without the household with the highest loss the mean loss falls, also when the model learns nothing."""
    settings, folder = {**settings, "demo": True, "learning-rate": 1e-9}, Path(settings["results-dir"])
    run_server(settings, seed=1)
    hardest = pd.read_csv(folder / "households.csv").set_index("household").loss.idxmax()
    files = [Path(file).stem for file in household_files("federation", settings["data-dir"])]
    everybody, questions = FakeGrid.get_node_ids, iter(range(99))

    def connected(grid):                                 # questions 2 and 3: the training and the scoring of round 1
        lost = next(questions) in (2, 3)
        return [node for node in everybody(grid) if not (lost and files[grid.partition[node]] == str(hardest))]

    monkeypatch.setattr(FakeGrid, "get_node_ids", connected)
    rounds = run_server(settings, seed=1)
    assert pd.read_csv(folder / "rounds.csv").scored.tolist() == [8, 7, 8] and rounds[1] < min(rounds[0], rounds[2])
    assert json.loads((folder / "results.json").read_text())["best"]["round"] != 1


def test_an_error_during_training_is_not_hidden(settings, monkeypatch):
    monkeypatch.setattr(client_app, "train", lambda *_: 1 / 0)
    with pytest.raises(RuntimeError, match="8 of 8 clients failed"):
        run_server(settings, seed=1)


def test_an_old_run_stops_when_a_newer_run_uses_its_folder(settings, monkeypatch):
    """After Ctrl-C the FedAvg run goes on inside Flower; started again, two runs would write in one folder."""
    folder = Path(settings["results-dir"])
    monkeypatch.setattr(server_app, "wait_for_clients", lambda *_: (folder / "owner.txt").write_text("2"))
    with pytest.raises(RuntimeError, match="a newer run"):
        run_server(settings, seed=1)                                 # this run has number 1
    assert not (folder / "rounds.csv").exists() and not (folder / "DONE").exists()


def test_the_test_period_stays_closed(settings):
    with pytest.raises(PermissionError):
        run_server({**settings, "test-metrics": True}, seed=1)
    assert not Path(settings["results-dir"]).exists()                # refused before the first round
    with pytest.raises(PermissionError):
        load_samples(household_files("federation", settings["data-dir"])[0], "test")


def test_a_container_reads_only_the_file_named_in_its_node_config(settings, invented):
    node, run = {"data-file": str(invented / "processed/households/895.npz")}, {**settings, "data-dir": ""}
    context = Context(run_id=1, node_id=1, node_config=node, state=RecordDict(), run_config=run)
    assert own_file(context) == node["data-file"] and load_samples(own_file(context), "train")["meter"] == 895


@pytest.mark.parametrize("method", ["local", "centralised", "gossip", "fedavg"])
def test_a_run_loads_the_scored_days_once_and_last(method, settings, monkeypatch):
    used = []
    for module in (variants, gossip, client_app):
        monkeypatch.setattr(module, "load_samples",
                            lambda file, split, *lock: used.append(split) or load_samples(file, split, *lock))
    if method == "fedavg":
        run_server(settings, seed=1)
    else:
        folder = Path(settings["results-dir"])
        folder.mkdir()
        (folder / "settings.json").write_text(json.dumps({**settings, "method": method}))
        (gossip if method == "gossip" else variants).main(folder)
    assert used.count("train") >= 8 and used.count("choose") >= 8              # 8 households
    assert used.count("report") == 8 and used[-1] == "report"                  # each one is scored once, at the end
    assert 0 < json.loads((Path(settings["results-dir"]) / "results.json").read_text())["seconds"] < 600
    for name in ("rounds.csv", "model.pt"):                                    # local-only has a model per household
        assert (Path(settings["results-dir"]) / name).exists() == (method != "local")


def test_the_recipe_is_scored_on_all_37_validation_days(settings, monkeypatch):
    monkeypatch.setattr(variants, "shared_model", new_model)         # no stored model is needed here
    folder = Path(settings["results-dir"])
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps({**settings, "method": "newcomer", "weeks": 3}))
    variants.main(folder)
    with open(folder / "households.csv", newline="") as file:
        rows = {(row["split"], row["num-examples"], row["samples"]) for row in csv.DictReader(file)}
    assert rows == {("validation", "37", "14")}          # 14 training days: the last 3 weeks before 1 October


def test_gossip_trains_every_household_on_its_own_model(settings):
    settings, folder = {**settings, "num-server-rounds": 1}, Path(settings["results-dir"]).with_name("gossip")
    files, trained = household_files("federation", settings["data-dir"]), []
    run_plain(settings, "gossip")
    for file in files:
        data, model = load_samples(file, "train"), new_model(settings)
        train(model, data, settings, shuffler(settings["seed"], 1, data["meter"]))
        trained.append(model.state_dict())
    stored = torch.load(folder / "model.pt")["output.weight"]
    by_hand = gossip.average(trained)["output.weight"]   # averaging in pairs does not change the mean of all models
    assert torch.allclose(stored, by_hand, atol=1e-7) and by_hand.abs().max() > 1e-4

    # The second table of gossip: every node scores the model that it has after the meeting with its peer
    own_models = gossip.merge_pairs(trained, gossip.draw_pairs(8, settings["seed"], 1))
    for file, weights, stored in zip(files, own_models, pd.read_csv(folder / "households_own_model.csv").mae):
        model.load_state_dict(weights)
        assert score_model(model, load_samples(file, "report"))["mae"] == pytest.approx(stored)
    rounds = pd.read_csv(folder / "rounds.csv")
    assert rounds["own-val-loss"][0] == pytest.approx(rounds["val-loss"][0])     # at the start all models are the same
    best_own = json.loads((folder / "results.json").read_text())["best_own"]     # their own best round
    assert best_own["own-val-loss"] == pytest.approx(rounds["own-val-loss"].min())


def test_the_own_models_of_gossip_are_scored_at_their_own_best_round(settings, monkeypatch):
    # Invented losses give the same best rounds on every processor: 1 for the average model, 2 for the own models
    folder, scores = Path(settings["results-dir"]).with_name("gossip"), []
    for rounds in (3, 2):                                # the second run ends at the best round of the own models
        losses = iter(np.repeat([3, 3, 1, 2, 2, 1, 2, 2], 8))    # per round: 8 times the average model, 8 own models
        monkeypatch.setattr(gossip, "mean_loss", lambda *_: next(losses))
        run_plain({**settings, "num-server-rounds": rounds}, "gossip")
        summary = json.loads((folder / "results.json").read_text())
        assert (summary["best"]["round"], summary["best_own"]["round"]) == (1, 2)
        scores.append(pd.read_csv(folder / "households_own_model.csv").mae.tolist())
        folder.rename(folder.with_name(f"{rounds} rounds"))
    assert scores[0] == scores[1]
