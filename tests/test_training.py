"""Models, shuffling, early stopping and fine-tuning."""
from pathlib import Path

import numpy as np
import pytest
import torch

from netload import variants
from netload.evaluate import naive_forecasts, naive_table
from netload.store import household_files, load_household
from netload.training import (best_epoch, copy_weights, load_samples, mean_loss, megabytes, new_model, score_model,
                              shuffler, train, train_until_best)
from netload.variants import last_weeks, newcomer_model, personal_model
from netload.windows import day_table


@pytest.fixture
def files(settings):
    return household_files("federation", settings["data-dir"])


def test_a_damaged_household_file_is_refused_by_name(files, tmp_path):
    broken = tmp_path / "41.npz"
    for content in (b"this is not a household file", Path(files[0]).read_bytes()[:5000], b""):
        broken.write_bytes(content)
        with pytest.raises(ValueError, match="41.npz is damaged"):
            load_household(broken)


@pytest.mark.parametrize("name", ["linear", "mlp", "cnn", "gru"])
def test_every_model_starts_at_the_smoothed_median_and_learns(name, settings, files):
    settings = {**settings, "model": name}
    model, data = new_model(settings), load_samples(files[0], "train")
    median = naive_forecasts(data["inputs"][:, :672].numpy())["smoothed median"]
    assert np.allclose(model(data["inputs"]).detach().numpy(), median, atol=1e-6)
    before = mean_loss(model, data)
    train(model, data, settings, shuffler(1, 1, 900), epochs=5)
    assert mean_loss(model, data) < before


def test_an_untrained_model_scores_in_kw_exactly_like_the_smoothed_median(settings, files):
    home = load_household(files[0])
    table = naive_table(900, "any", *day_table(home["day"], home["quarter"], home["net_kw"]), "validation")
    network, days_at_once = new_model(settings), []
    network.register_forward_pre_hook(lambda _, inputs: days_at_once.append(len(inputs[0])))
    median, model = table[4], score_model(network, load_samples(files[0], "validation"))
    assert median["forecast"] == "smoothed median"
    for metric in ("mae", "rmse", "mase", "r2", "peak_error"):
        assert model[metric] == pytest.approx(median[metric], rel=1e-4)
    assert 0 < model["forecast-seconds"] < 1
    assert days_at_once == [37, 1]                       # all days for the scores, then one day alone for the seconds


def test_same_seed_gives_the_same_shuffling():
    def order(*key):
        return torch.randperm(259, generator=shuffler(*key)).tolist()

    assert order(1, 5, 41) == order(1, 5, 41)
    assert order(1, 5, 41) not in (order(2, 5, 41), order(1, 6, 41), order(1, 5, 59))     # seed, round, household


def test_early_stopping_may_keep_the_model_it_started_from(settings, files):
    model, data = new_model(settings), load_samples(files[0], "train")
    start = copy_weights(model)
    losses = train_until_best(model, data, data, {**settings, "learning-rate": 1000.0})       # far too large
    assert losses[-1] > losses[0] and best_epoch(losses) == 0
    assert all(torch.equal(start[name], values) for name, values in model.state_dict().items())


def test_an_epoch_that_exploded_is_never_the_best_one():
    assert best_epoch([0.5, float("nan"), 0.4, float("nan")]) == 2


def test_fine_tuning_of_the_output_layer_leaves_the_body_alone(settings, files, tmp_path):
    shared = new_model({**settings, "seed": 2})          # a new model of this run (seed 1) has other weights
    torch.save(shared.state_dict(), tmp_path / "model.pt")
    settings = {**settings, "method": "finetune", "shared-model": str(tmp_path / "model.pt")}
    for layers in ("output", "all"):
        tuned, losses = personal_model(files[0], {**settings, "finetune-layers": layers}, choose="choose")
        assert best_epoch(losses) > 0 and not torch.equal(tuned.output.weight, shared.output.weight)
        assert torch.equal(tuned.body[0].weight, shared.body[0].weight) == (layers == "output")


def test_a_new_household_uses_only_its_last_weeks_before_the_scored_period(files):
    def dates(weeks, before):
        return last_weeks(files[0], weeks, before)["dates"]

    assert [len(dates(weeks, "2024-11-15")) for weeks in range(1, 9)] == [0, 7, 11, 13, 20, 27, 34, 41]
    assert [len(dates(weeks, "2024-10-01")) for weeks in (1, 2, 8)] == [0, 7, 49]
    assert dates(8, "2024-11-15").min() == np.datetime64("2024-09-27")         # its first input day is 20 September
    assert dates(8, "2024-10-01").max() == np.datetime64("2024-09-30")
    first = last_weeks(files[0], 2, "2024-10-01")
    assert torch.equal(first["targets"], load_samples(files[0], "train")["targets"][-7:])


def test_a_new_household_trains_a_fixed_number_of_epochs_or_keeps_the_shared_model(settings, files, tmp_path):
    shared = new_model({**settings, "seed": 2})          # a new model of this run (seed 1) has other weights
    torch.save(shared.state_dict(), tmp_path / "model.pt")
    settings = {**settings, "method": "newcomer", "shared-model": str(tmp_path / "model.pt"), "newcomer-epochs": 2}
    same, samples = newcomer_model(files[0], {**settings, "weeks": 1}, before="2024-10-01")
    assert samples == 0 and torch.equal(same.body[0].weight, shared.body[0].weight)
    tuned, samples = newcomer_model(files[0], {**settings, "weeks": 3}, before="2024-10-01")
    for epoch in (1, 2):                                 # the same by hand: 2 epochs on these 14 days
        train(shared, last_weeks(files[0], 3, "2024-10-01"), settings, shuffler(settings["seed"], epoch, 900))
    assert samples == 14 and torch.allclose(tuned.output.weight, shared.output.weight, atol=1e-7)


def test_the_centralised_model_stops_on_the_days_that_choose(settings, files, tmp_path, monkeypatch):
    used, pooled = [], variants.pooled
    monkeypatch.setattr(variants, "pooled", lambda files, split: used.append(split) or pooled(files, split))
    variants.centralised_model(files, settings, tmp_path, "choose")
    assert used == ["train", "choose"]


def test_training_minimises_the_absolute_error(settings):
    settings = {**settings, "model": "linear", "batch-size": 1, "learning-rate": 0.0}
    data = {"inputs": torch.zeros(2, 680), "targets": torch.tensor([[1.0], [3.0]]).repeat(1, 96)}
    loss = train(new_model(settings), data, settings, shuffler(1, 1, 1))
    assert loss == pytest.approx(2.0)                    # the forecast stays 0: (1 + 3) / 2, the squared error is 5


def test_the_calendar_is_not_divided_by_the_scale(files):
    calendar = load_samples(files[0], "train")["inputs"][:, 672:]
    assert calendar.unique().tolist() == [0, 1]          # weekday and holiday: only the readings before them are scaled


def test_three_steps_of_sgd_with_momentum_by_hand(settings):
    settings = {**settings, "model": "linear", "optimizer": "sgd", "learning-rate": 0.96}
    data = {"inputs": torch.zeros(4, 680), "targets": torch.ones(4, 96)}
    model = new_model(settings)                          # its first forecast is 0, the target is 1
    train(model, data, settings, shuffler(1, 1, 1), epochs=3)        # one batch per epoch; the slope is always 1/96
    # the steps are 0.96/96 = 0.01, then 0.01 + 0.9 x 0.01 = 0.019, then 0.01 + 0.9 x 0.019 = 0.0271
    assert model.output.bias.tolist() == pytest.approx([0.01 + 0.019 + 0.0271] * 96)


def test_early_stopping_keeps_the_weights_of_the_best_epoch(settings, files):
    training, validation = load_samples(files[0], "train"), load_samples(files[0], "choose")
    model, settings = new_model(settings), {**settings, "learning-rate": 0.003, "max-epochs": 100, "patience": 3}
    losses = train_until_best(model, training, validation, settings)
    best = best_epoch(losses)
    assert best > 0 and len(losses) == best + 1 + 3      # losses[0] is the start; 3 epochs after the best one it stops
    assert mean_loss(model, validation) == min(losses)
    assert len(train_until_best(new_model(settings), training, validation, {**settings, "max-epochs": 2})) == 1 + 2


def test_the_size_of_the_mlp_on_the_network(settings):
    weights = 680 * 96 + 96 + 2 * (96 * 96 + 96)         # three layers with 96 outputs each, together 84,000
    assert megabytes(new_model(settings).state_dict()) == pytest.approx(4 * weights / 1e6)         # 4 bytes each
