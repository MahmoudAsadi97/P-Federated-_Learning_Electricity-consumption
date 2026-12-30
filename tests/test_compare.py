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
    write_run(tmp_path, "local_s1", [1.0])
    write_run(tmp_path, "local_s2", [1.0])
    write_run(tmp_path, "fedavg_s1", [1.0])
    with pytest.raises(ValueError, match="same number of seeds"):
        read_scores(tmp_path)
    write_run(tmp_path, "fedavg_s2", [1.0], done=False)
    with pytest.raises(FileNotFoundError, match="fedavg_s2 is not finished"):
        read_scores(tmp_path)


def test_experiment_2_is_compared_with_fedavg_of_the_same_seeds(tmp_path):
    for seed in (1, 2, 3):
        write_run(tmp_path / "exp1", f"fedavg_s{seed}", [1.0])
    write_run(tmp_path / "exp2", "epochs5_s1", [1.0])                            # the short version with one seed
    assert sorted(read_scores(tmp_path / "exp2").variant) == ["epochs5", "fedavg"]


def test_better_equal_and_worse_by_hand():
    other = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = compare(other + [-0.3, -0.1, 1e-9, 0.2, -0.2], other)               # the third difference is rounding
    assert (result["better"], result["equal"], result["worse"], result["better %"]) == (3, 1, 1, 60)
    assert result["mean change %"] == pytest.approx(-100 * 0.4 / 15)              # the sum of `other` is 15
    assert result["median change kW"] == pytest.approx(-0.1)
    assert result["from %"] < 60 < result["to %"]
    assert compare(other, other)["p"] == 1


def test_five_households_can_never_reach_five_percent():
    other = pd.Series(np.ones(5))
    assert compare(other - [0.1, 0.2, 0.3, 0.4, 0.5], other)["p"] == pytest.approx(0.0625)      # 2 / 2^5


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])     # 3 x 0.01, 1 x 0.04, 2 x 0.03
    assert holm([0.9, 0.5]).tolist() == [1, 1]


def test_the_fewest_weeks_need_a_gain_and_a_corrected_p_value():
    table = pd.DataFrame({"median change kW": [0.0, 0.1, -0.1, -0.1, -0.2],
                          "p corrected": [np.nan, 0.01, 0.06, 0.04, 0.01]}, index=[f"weeks{n}" for n in range(1, 6)])
    assert weeks_needed(table) == "weeks4"               # 2 weeks are worse, 3 weeks are not significant
    assert weeks_needed(table[:3]) is None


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
    assert converged_round([10, 6, 2, 1.0, 0, 0.5]) == 3                    # 10 - 0.9 x 10 = 1: reached in round 3
    assert converged_round([1, 2, 3]) == 0                                  # never better than the naive forecast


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


def test_the_tables_of_an_experiment_by_hand(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import tables
    homes = pd.read_csv(HOUSEHOLD_LIST).drop_duplicates("group")[:3]                     # one of each of three types

    def rows(variant, *values):                          # the same three values for every measure
        facts = {"household": homes.meter, "split": "report", "seed": 1, "forecast-seconds": 0.001}
        return pd.DataFrame({"variant": variant, **facts, **{metric: values for metric in tables.METRICS}})

    scores = pd.concat([rows("fedavg", 1.0, 2.0, 6.0), rows("gossip", 2.0, 3.0, 10.0), rows("hybrid", 1.0, 4.0, 7.0)])
    naive = pd.concat([rows(name, 6.0, 6.0, 6.0) for name in [*AGREED, START]])
    monkeypatch.setattr(tables, "read_scores", lambda _: scores)
    monkeypatch.setattr(tables, "naive_scores", lambda *_: naive)
    monkeypatch.setattr(tables, "training", lambda _: pd.DataFrame())
    tables.main(tmp_path)

    def table(name):
        return pd.read_csv(tmp_path / f"tables/{name}.csv", index_col=0)

    fedavg, methods = table("overall").loc["fedavg"], table("three_methods")
    assert fedavg["against naive %"] == -50              # a mean of 3 against 6
    assert fedavg["better than naive %"] == pytest.approx(200 / 3)                       # the third household is equal
    for metric in tables.METRICS:
        assert fedavg[metric] == 3 and fedavg[f"median {metric}"] == 2
        assert table(f"{metric}_per_type").loc["gossip", homes.group].tolist() == [2, 3, 10]
        assert methods[metric].tolist() == [2, 1, -1]    # gossip - fedavg, hybrid - fedavg, hybrid - gossip
