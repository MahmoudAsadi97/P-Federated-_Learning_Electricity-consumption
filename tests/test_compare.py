"""Statistics on small examples that can be checked by hand."""
import json

import numpy as np
import pandas as pd
import pytest

from netload import results
from netload.compare import (AGREED, START, best_naive, compare, compare_groups, converged_round, holm, naive_scores,
                             per_household, read_scores, weeks_needed)
from netload.config import HOUSEHOLD_LIST, ROOT
from netload.evaluate import naive_table


def write_run(experiment, name, mae, done=True):
    """A finished run with one line per household, as the results store writes it."""
    folder = experiment / name
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps({}))
    pd.DataFrame({"split": "report", "household": range(1, len(mae) + 1), "mae": mae}).to_csv(folder / "households.csv")
    if done:
        (folder / "DONE").touch()


def test_the_average_over_the_seeds_is_taken_per_household(tmp_path):
    write_run(tmp_path, "local_s1", [1.0, 4.0])
    write_run(tmp_path, "local_s2", [3.0, 2.0])
    write_run(tmp_path, "local_s3", [8.0, 3.0])
    assert per_household(read_scores(tmp_path)).local.tolist() == [4.0, 3.0]     # the median would give 3 and 3


def test_a_missing_run_or_seed_is_not_averaged_away(tmp_path):
    with pytest.raises(FileNotFoundError, match="no runs in"):
        read_scores(tmp_path)
    write_run(tmp_path, "local_s1", [1.0])
    write_run(tmp_path, "local_s2", [1.0])
    write_run(tmp_path, "fedavg_s1", [1.0])
    with pytest.raises(ValueError, match="same number of seeds"):
        read_scores(tmp_path)
    write_run(tmp_path, "fedavg_s2", [1.0], done=False)
    with pytest.raises(FileNotFoundError, match="fedavg_s2 is not finished"):
        read_scores(tmp_path)
    write_run(tmp_path / "scale", "local_s1", [1.0, 2.0])
    write_run(tmp_path / "scale", "fedavg_s1", [1.0])    # on fewer households than the other one
    with pytest.raises(ValueError, match="same number of seeds and households"):
        read_scores(tmp_path / "scale")


@pytest.mark.parametrize("households, rounds", [([1, 2, 1, 2], [0, 1, 2]), ([1, 2], [0, 1, 0, 1, 2]), ([1, 2], [1, 2])])
def test_a_folder_that_two_processes_wrote_into_is_refused(households, rounds, tmp_path):
    write_run(tmp_path, "gossip_s1", [1.0, 2.0])
    pd.DataFrame({"round": [0, 1, 2]}).to_csv(tmp_path / "gossip_s1/rounds.csv")
    assert len(read_scores(tmp_path)) == 2
    pd.DataFrame({"split": "report", "household": households, "mae": 1.0}).to_csv(tmp_path / "gossip_s1/households.csv")
    pd.DataFrame({"round": rounds}).to_csv(tmp_path / "gossip_s1/rounds.csv")
    with pytest.raises(ValueError, match="two processes wrote into .*gossip_s1"):
        read_scores(tmp_path)


def test_experiment_2_is_compared_with_fedavg_of_the_same_seeds(tmp_path):
    for seed in (1, 2, 3):
        write_run(tmp_path / "exp1", f"fedavg_s{seed}", [1.0])
    write_run(tmp_path / "exp2", "epochs5_s1", [1.0])                            # the short version with one seed
    assert sorted(read_scores(tmp_path / "exp2").variant) == ["epochs5", "fedavg"]


def test_gossip_also_gets_a_line_for_the_own_models_of_the_nodes(tmp_path):
    write_run(tmp_path, "gossip_s1", [1.0, 2.0])
    own = pd.DataFrame({"split": "report", "household": [1, 2], "mae": [3.0, 4.0]})
    own.to_csv(tmp_path / "gossip_s1/households_own_model.csv")
    table = per_household(read_scores(tmp_path))
    assert table.gossip.tolist() == [1, 2] and table.gossip_own.tolist() == [3, 4]


def test_better_equal_and_worse_by_hand():
    other = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = compare(other + [-0.3, -0.1, 1e-9, 0.2, -0.2], other)               # the third difference is rounding
    assert (result["better"], result["equal"], result["worse"], result["better %"]) == (3, 1, 1, 60)
    assert result["mean change %"] == pytest.approx(-100 * 0.4 / 15)              # the sum of `other` is 15
    assert result["median change kW"] == pytest.approx(-0.1)
    assert [result["from %"], result["to %"]] == pytest.approx([23.07, 88.24], abs=0.01)         # Wilson, 95%
    assert compare(other, other)["p"] == 1
    two_each = compare(other + [-0.4, -0.3, 0.1, 0.2, 0], other)                  # 2 better, 2 worse, 1 equal
    assert two_each["p"] == pytest.approx(2 * 6 / 2 ** 4)                         # 6 of 16 patterns are as far out


def test_five_households_can_never_reach_five_percent():
    other = pd.Series(np.ones(5))
    assert compare(other - [0.1, 0.2, 0.3, 0.4, 0.5], other)["p"] == pytest.approx(0.0625)      # 2 / 2^5


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])     # 3 x 0.01, 1 x 0.04, 2 x 0.03
    assert holm([0.9, 0.6]).tolist() == [1, 1]


def test_the_fewest_weeks_need_a_gain_and_a_corrected_p_value():
    table = pd.DataFrame({"mean change %": [0, -1, -1, 2, -1, -2], "median change kW": [0, 0, -0.1, -0.1, -0.1, -0.2],
                          "p corrected": [np.nan, 0.01, 0.05, 0.01, 0.04, 0.01]},
                         index=[f"weeks{number}" for number in range(1, 7)])
    assert weeks_needed(table) == "weeks5"               # 2: the median is 0, 3: at the limit, 4: the mean is worse
    assert weeks_needed(table[:4]) is None


@pytest.mark.parametrize("label, types", [("heat pump", "WP"), ("electric vehicle", "EV"),
                                          ("solar panels", "enkel_ZP|met_ZP")])
def test_groups_cover_the_8_types_and_the_3_attributes(label, types):
    homes = pd.read_csv(HOUSEHOLD_LIST).query("role == 'federation'").set_index("meter")
    other = pd.Series(1.0, index=homes.index)
    table = compare_groups(other - 0.1 * homes.group.str.contains(types), other).set_index("group")
    assert table.households.tolist() == [160] + [20] * 8 + [80] * 6
    assert table.better[f"with {label}"] == 80 and table.better[f"without {label}"] == 0
    assert table["p corrected"].count() == 8


def test_converged_at_90_percent_of_the_whole_improvement():
    assert converged_round([12, 8, 4, 3.0, 2, 2.5]) == 3                    # 12 - 0.9 x 10 = 3: reached in round 3
    assert converged_round([1, 2, 3]) == 0                                  # never better than the start in round 0


def test_the_average_of_a_run_is_the_mean_over_the_households():
    rows = [dict.fromkeys(results.METRICS, value) for value in (1.0, 2.0, 6.0)]
    assert results.averages(rows) == dict.fromkeys(results.METRICS, 3.0)                 # the median would be 2


def test_the_best_naive_forecast_is_the_one_of_the_four_with_the_lowest_mean():
    mae = pd.DataFrame({"yesterday": [1.0, 1.0, 100.0], "same weekday last week": 9.0, "7-day mean": 4.0,
                        "7-day median": 5.0, START: 0.0})
    assert best_naive(mae) == "7-day mean"               # yesterday has the lowest median; the start is not one of them


def test_the_naive_forecasts_are_scored_on_the_days_of_the_models(households, tables):
    meter, group = households[0]["meter"], households[0]["group"]
    by_hand = [row["mae"] for row in naive_table(meter, group, *tables[0], "report")]
    assert naive_scores([meter], "report").mae.tolist() == by_hand


def make_tables(folder, monkeypatch, homes, errors):
    """Run scripts/tables.py on invented errors: one value per household and variant, the same for every measure."""
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import tables

    def rows(variant, values):
        facts = {"household": homes.meter, "split": "report", "seed": 1, "samples": 7,
                 "forecast-seconds": np.arange(len(homes)) ** 2 / 1000}
        return pd.DataFrame({"variant": variant, **facts, **{metric: values for metric in tables.METRICS}})

    naive = {START: 4.0, **dict.fromkeys(AGREED, 6.0)}
    monkeypatch.setattr(tables, "read_scores", lambda _: pd.concat([rows(*item) for item in errors.items()]))
    monkeypatch.setattr(tables, "naive_scores", lambda *_: pd.concat([rows(*item) for item in naive.items()]))
    monkeypatch.setattr(tables, "training", lambda _: pd.DataFrame())
    folder.mkdir()
    for _ in range(2):                                   # a second time must work too
        tables.main(folder)
    return lambda name: pd.read_csv(folder / f"tables/{name}.csv", index_col=0)


def test_the_tables_of_experiment_1_by_hand(tmp_path, monkeypatch, capsys):
    homes = pd.read_csv(HOUSEHOLD_LIST).iloc[[0, 1, 2, 27]]          # three households of one type, one of the next
    table = make_tables(tmp_path / "exp1", monkeypatch, homes, {
        "fedavg": [1.0, 2.0, 6.0, 3.0], "gossip": [2.0, 3.0, 10.0, 9.0], "hybrid": [1.0, 4.0, 7.0, 4.0],
        "local": 5.0, "finetune_all": 1.5, "gossip_own": 2.5})
    overall, methods = table("overall"), table("three_methods")
    fedavg = overall.loc["fedavg"]
    assert overall.index[0] == "finetune_all"            # the lowest MAE on top
    assert fedavg["ms per forecast"] == pytest.approx(3.5)                               # the mean of 0, 1, 4 and 9
    assert fedavg["against naive %"] == -50 and fedavg["against start %"] == -25         # a mean of 3 against 6 and 4
    assert fedavg["better than naive %"] == 75           # the third household is equal
    for metric in ("mae", "rmse", "mase", "r2", "peak_error"):
        assert fedavg[metric] == 3 and fedavg[f"median {metric}"] == 2.5
        assert table(f"{metric}_per_type").loc["gossip", homes.group.unique()].tolist() == [5, 9]
        assert methods[metric].tolist() == [3, 1, -2, -0.5]      # gossip and hybrid - fedavg, hybrid - gossip, and the
    assert methods.index[-1] == "gossip_own minus fedavg"        # households' own gossip models - fedavg
    assert table("fedavg_against").loc["gossip", "mean change %"] == -50                 # 3 against 6
    # The mean of finetune_all is 1.5. The others have 6 (naive forecasts), 4 (start), 5 (local) and 3 (fedavg)
    for other, change in (("naive", -75), ("7-day-median", -75), ("start", -62.5), ("local", -70), ("shared", -50)):
        assert table(f"finetune_all_against_{other}")["mean change %"][0] == pytest.approx(change)
    printed = capsys.readouterr().out
    wanted = ("split 'report'\naveraged over 1 seeds\n", "\noverall\n", "\nsuccess criteria\n2. ")
    assert all(words in printed for words in wanted)


def test_the_tables_of_a_folder_with_only_the_three_methods(tmp_path, monkeypatch):
    homes = pd.read_csv(HOUSEHOLD_LIST)[:8]
    table = make_tables(tmp_path / "three", monkeypatch, homes, {"fedavg": 1.0, "gossip": 2.0, "hybrid": 4.0})
    assert table("three_methods").mae.tolist() == [1, 3, 2]
    assert table("fedavg_against")["mean change %"].tolist()[2:] == [0, -50, -75]        # after two naive forecasts


def test_the_tables_of_experiment_3_and_of_the_recipe_by_hand(tmp_path, monkeypatch, capsys):
    homes, steps = pd.read_csv(HOUSEHOLD_LIST).query("role == 'new'")[:8], np.arange(1, 9) / 10
    weeks = make_tables(tmp_path / "exp3", monkeypatch, homes, {
        "weeks1": 2.0, "weeks2": 2 + steps, "weeks3": 2 - steps})("weeks")
    assert weeks.columns[0] == "training days" and weeks["training days"].tolist() == [7, 7, 7]
    assert weeks["mean change %"].tolist() == pytest.approx([0, 22.5, -22.5])            # 0.45 against 2: weeks1
    assert weeks["p corrected"].tolist()[1:] == pytest.approx([2 / 2 ** 8 * 2] * 2)      # Holm: 2 tests
    assert "a significant gain needs weeks3" in capsys.readouterr().out                  # 2 weeks make it worse
    recipe = make_tables(tmp_path / "recipe", monkeypatch, homes, {
        "shared": 2.0, "all_weeks2": 1.7, "all_weeks4": 1.7, "all_weeks8": 1.7,
        "output_weeks2": 1.8, "output_weeks4": 1.8, "output_weeks8": 1.2})("recipe")
    assert recipe.index.tolist() == ["output", "all", "shared"]                          # the best one on top
    assert recipe["mean change %"].tolist() == pytest.approx([-20, -15, 0])              # the mean of -10, -10 and -40


def test_the_cost_of_a_run_counts_until_it_has_converged(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import tables
    folder = tmp_path / "fedavg_s1"
    folder.mkdir()
    (folder / "settings.json").write_text("{}")
    (folder / "results.json").write_text(json.dumps({"weights": 10, "seconds": 120, "best": {"round": 4}}))
    pd.DataFrame({"val-loss": [12, 8, 4, 3, 2, 2.5], "megabytes": [0, 2, 2, 2, 2, 2],
                  "seconds": [90, 80, 5, 1, 3, 4]}).to_csv(folder / "rounds.csv")
    assert tables.training(tmp_path).loc["fedavg_s1"].to_dict() == {
        "weights": 10, "minutes": 2, "lowest val-loss": 2, "best round": 4, "converged": 3, "last round": 5,
        "megabytes": 6,                                  # rounds 0 to 3
        "seconds per round": 3.5,                        # the middle of rounds 2 to 5
        "megabytes to equal loss": 8}                    # it is the only run: rounds 0 to 4, its best one


def test_the_traffic_is_also_compared_at_one_loss_that_every_run_reaches(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import tables
    for run, losses in {"fedavg_s1": [12, 8, 4, 2], "gossip_s1": [12, 9, 7, 7.5]}.items():
        folder = tmp_path / run
        folder.mkdir()
        (folder / "settings.json").write_text("{}")
        (folder / "results.json").write_text(json.dumps({"weights": 1, "seconds": 1, "best": {"round": 0}}))
        pd.DataFrame({"val-loss": losses, "megabytes": [0, 10, 10, 10], "seconds": 1}).to_csv(folder / "rounds.csv")
    # gossip never gets below 7. FedAvg is there in round 2; its own convergence is in round 3
    assert tables.training(tmp_path)["megabytes to equal loss"].tolist() == [20, 20]
    assert tables.training(tmp_path).megabytes.tolist() == [30, 20]


def test_the_cost_of_a_variant_is_the_mean_over_its_seeds(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import tables
    overall = pd.DataFrame({"mae": {"finetune_all": 0.4, "fedavg": 0.5, "gossip": 0.6, "smoothed median": 0.7}})
    runs = pd.DataFrame({"weights": 1, "best round": [None, 200, 100, 90], "converged": [None, 110, 130, 50],
                         "megabytes": [None, 11, 13, 5], "megabytes to equal loss": [None, 4, 6, 8]},
                        index=["finetune_all_s1", "fedavg_s1", "fedavg_s2", "gossip_s1"])
    table = tables.cost(overall, runs)                   # fine-tuning and the smoothed median have no rounds
    assert table.to_dict("index") == {
        "fedavg": {"mae": 0.5, "best round": 150, "converged": 120, "megabytes": 12, "megabytes to equal loss": 5},
        "gossip": {"mae": 0.6, "best round": 90, "converged": 50, "megabytes": 5, "megabytes to equal loss": 8}}


def test_one_seed_cannot_show_that_training_is_repeatable(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import tables
    mae = pd.DataFrame({**dict.fromkeys([*AGREED, START, "fedavg", "local"], 2.0), "finetune_all": [1.0] * 5})
    scores = pd.DataFrame({"variant": "fedavg", "seed": [1, 1, 2, 2], "mae": 2.0})
    assert "(below 5%: True)" in tables.criteria(scores, mae)[0]
    assert "(below 5%: False)" in tables.criteria(scores[scores.seed == 1], mae)[0]


def test_households_without_a_change_stay_in_the_wilcoxon_test():
    other = pd.Series(np.ones(7))
    p_value = compare(other + [0, 0, -0.1, -0.2, 0.3, -0.4, -0.5], other)["p"]
    # The two zeros take ranks 1 and 2, so the one worse household has rank 5. The 5 changes have 32 patterns of plus
    # and minus. In 4 of them the ranks with a plus add up to at most 5: none, 3, 4 or 5. Without the zeros: in 5 of 32
    assert p_value == pytest.approx(2 * 4 / 32)


def test_the_success_criteria_by_hand(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import tables
    mae = pd.DataFrame({**dict.fromkeys(AGREED, 4.0), START: 3.0, "fedavg": 2.0, "local": 1.0,
                        "finetune_all": [0.5, 0.9, 1.5, 1.8, 5.0]})                      # mean 1.94
    scores = pd.DataFrame({"variant": "fedavg", "seed": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                           "mae": [1, 1, 4, 1, 1, 4.3, 1, 1, 4.6]})      # the means of the seeds: 2, 2.1 and 2.2
    two, three, learned, four, six = tables.criteria(scores, mae)
    assert "differ by 10.00%" in two and "-51.50%" in three and "-35.33%" in learned     # against 4 and against 3
    assert "better than local-only for 40%" in four      # 2 of 5 are below 1
    assert "-3.00%, better for 80%" in six               # against the shared model: 4 of 5 are below 2


def test_the_raspberry_pi_criterion_by_hand(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    from check_pis import check_pis
    rounds = pd.DataFrame({"round": range(6), "trained": [0, 7, 7, 7, 7, 7], "scored": 7, "seconds": 50.0})
    log = pd.DataFrame({"run": ["1"] + ["2"] * 11,                                         # run 1 is an older one
                        "message": ["002_train", "000_query"] + ["001_evaluate", "002_train"] * 5,
                        "seconds": [99, 0] + [1, 4] * 5, "memory-mb": [2000] + [600] * 11})
    good = check_pis(rounds, 7, "2", {"pi-1": log, "pi-2": log})
    assert list(good) == ["5 of 5 rounds with all 7 clients, 5 needed", "slowest round 50 s, limit 180",
                          "pi-1: trained 5 times, 4.0 s each", "pi-1: highest memory 600 MB, limit 953",
                          "pi-2: trained 5 times, 4.0 s each", "pi-2: highest memory 600 MB, limit 953"]
    assert all(good.values())
    late, slow = rounds.assign(trained=[0, 7, 7, 6, 7, 7]), rounds.assign(seconds=[50, 50, 50, 180, 50, 50])
    for what, table, one, two in (("4 of 5 rounds", late, log, log), ("slowest round 180 s", slow, log, log),
                                  ("4 of 4 rounds", rounds[:5], log[:-2], log[:-2]),
                                  ("pi-2: no log.csv of this run", rounds, log, log[:1]),
                                  ("pi-2: trained 4 times", rounds, log, log[:-2]),
                                  ("pi-2: highest memory 953", rounds, log, log.replace(600, 953))):
        facts = check_pis(table, 7, "2", {"pi-1": one, "pi-2": two})
        wrong = [sentence for sentence, fine in facts.items() if not fine]
        assert len(wrong) == 1 and wrong[0].startswith(what), (what, wrong)
