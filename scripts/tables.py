"""All tables of one experiment:  python scripts/tables.py results/exp1      (or any other folder in results/)

Prints them and writes them as CSV files into the folder `tables` of the experiment.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from netload.compare import (START, best_naive, compare, compare_groups, converged_round, holm, naive_scores,
                             per_household, read_scores, run_folders, weeks_needed)
from netload.config import HOUSEHOLD_LIST

PRIMARY = "finetune_all"           # the personalised model of criteria 3, 4 and 6: fixed before the tag config-v1
METRICS = ["mae", "rmse", "mase", "r2", "peak_error"]
NOTES = {"overall": "ms per forecast: FedAvg is measured while several clients compute at the same time, so it looks\n"
                    "slower than the same network in another variant. Compare it in experiments/round_time.yaml.",
         "training": "Experiment 1: do not compare the minutes and the seconds per round of FedAvg with those of\n"
                     "gossip and hybrid. Flower trains on all processors, the others on one. The experiment\n"
                     "round_time.yaml measures all three in the same loop."}


def overall(scores, naive):
    """One row per variant: mean and median over the households, compared with the best naive forecast and the start."""
    everything = pd.concat([scores, naive])
    table = pd.DataFrame({metric: per_household(everything, metric).mean() for metric in METRICS})
    mae = per_household(everything)
    for metric in METRICS:
        table.insert(table.columns.get_loc(metric) + 1, f"median {metric}", per_household(everything, metric).median())
    for words, other in (("naive", best_naive(mae)), ("start", START)):
        against = pd.DataFrame({name: compare(mae[name], mae[other]) for name in mae}).T
        table[f"against {words} %"], table[f"better than {words} %"] = against["mean change %"], against["better %"]
    table["ms per forecast"] = 1000 * per_household(scores, "forecast-seconds").mean()
    return table.sort_values("mae")


def training(folder):
    """One row per run: weights, minutes, lowest validation loss, and for runs with rounds what the rounds cost."""
    rows, logs = [], {}
    for run in run_folders(folder):
        summary = json.loads((run / "results.json").read_text())
        row = {"run": run.name, "weights": summary["weights"], "minutes": summary["seconds"] / 60}
        if (run / "rounds.csv").exists():                # not for a variant with one model per household
            rounds = pd.read_csv(run / "rounds.csv")
            row["lowest val-loss"] = rounds["val-loss"].min()                           # only to look at
        if "best" in summary:
            ready = converged_round(rounds["val-loss"])
            row |= {"best round": summary["best"]["round"], "converged": ready, "last round": len(rounds) - 1,
                    "megabytes": rounds.megabytes[:ready + 1].sum(),                    # until it has converged
                    "seconds per round": rounds.seconds[2:].median()}                   # rounds 0 and 1 start slowly
            logs[run.name] = rounds
        rows.append(row)
    table = pd.DataFrame(rows).set_index("run")
    if logs:                                             # a run can converge early to a worse model, so also compare
        equal = max(log["val-loss"].min() for log in logs.values())        # the traffic until all have the same loss
        for run, log in logs.items():
            table.loc[run, "megabytes to equal loss"] = log.megabytes[:(log["val-loss"] <= equal).argmax() + 1].sum()
    return table


def cost(table, runs):
    """Sub-question 8: the error of every variant and its rounds and megabytes, averaged over the seeds."""
    means = runs.groupby(lambda run: run.rsplit("_s", 1)[0]).mean()
    columns = ["best round", "converged", "megabytes", "megabytes to equal loss"]
    return table[["mae"]].join(means[columns].dropna(), how="inner")


def criteria(scores, mae):
    """Success criteria 2, 3, 4 and 6 in words; criterion 5 is in the tables `overall` and `three_methods`."""
    seeds, best = scores[scores.variant == "fedavg"].groupby("seed").mae.mean(), best_naive(mae)
    spread = 100 * (seeds.max() - seeds.min()) / seeds.min()
    naive, start, local, shared = (compare(mae[PRIMARY], mae[other]) for other in (best, START, "local", "fedavg"))
    return [f"2. {len(seeds)} seeds differ by {spread:.2f}% (below 5%: {len(seeds) > 1 and spread < 5})",
            f"3. mean MAE {naive['mean change %']:+.2f}% against the {best} (below 0: {naive['mean change %'] < 0}); "
            f"better for {naive['better %']:.3g}% of the households (target 60%: {naive['better %'] >= 60})",
            f"   what learning adds to the {START}: mean MAE {start['mean change %']:+.2f}%, "
            f"better for {start['better %']:.3g}%",
            f"4. better than local-only for {local['better %']:.3g}% (minimum 60%: {local['better %'] >= 60}); "
            f"95% interval {local['from %']:.0f} to {local['to %']:.0f}%",
            f"6. against the shared model: mean MAE {shared['mean change %']:+.2f}%, "
            f"better for {shared['better %']:.3g}%, Wilcoxon p = {shared['p']:.3g}"]


def main(folder):
    """Make every table that fits the runs in this folder."""
    folder = Path(folder)
    scores = read_scores(folder)
    naive = naive_scores(sorted(scores.household.unique()), scores.split.iloc[0])
    mae, variants = per_household(pd.concat([scores, naive])), sorted(set(scores.variant))
    group = pd.read_csv(HOUSEHOLD_LIST).set_index("meter").group
    tables = {"overall": overall(scores, naive), "training": training(folder)}
    if "converged" in tables["training"]:
        tables["cost"] = cost(tables["overall"], tables["training"])
    for metric in METRICS:
        table = per_household(pd.concat([scores, naive]), metric)
        tables[f"{metric}_per_type"] = table.groupby(group[table.index], sort=False).mean().T
    if PRIMARY in mae:
        for words, other in (("naive", best_naive(mae)), ("7-day-median", "7-day median"), ("start", START),
                             ("local", "local"), ("shared", "fedavg")):
            tables[f"{PRIMARY}_against_{words}"] = compare_groups(mae[PRIMARY], mae[other])
    if "fedavg" in mae:
        others = [best_naive(mae), START, *variants]
        tables["fedavg_against"] = pd.DataFrame({name: compare(mae.fedavg, mae[name]) for name in others}).T
    if {"fedavg", "gossip", "hybrid"} <= set(variants):  # criterion 5
        means, pairs = tables["overall"][METRICS], (("gossip", "fedavg"), ("hybrid", "fedavg"), ("hybrid", "gossip"),
                                                    ("gossip_own", "fedavg"), ("hybrid_own", "fedavg"))
        tables["three_methods"] = pd.DataFrame({f"{a} minus {b}": means.loc[a] - means.loc[b] for a, b in pairs
                                                if a in means.index}).T
    if "weeks1" in mae:                                  # Experiment 3; 1 week is the shared model itself
        tables["weeks"] = pd.DataFrame({name: compare(mae[name], mae.weeks1) for name in variants}).T
        tables["weeks"].insert(0, "training days", scores.groupby("variant").samples.first())
        later = tables["weeks"].index[1:]                # 7 tests against the shared model
        tables["weeks"].loc[later, "p corrected"] = holm(tables["weeks"].p[later])
    if "shared" in mae:                                  # recipe.yaml: the mean over 2, 4 and 8 weeks per recipe
        table = pd.DataFrame({name: compare(mae[name], mae.shared) for name in variants}).T
        table = table[["mean change %", "better %"]].groupby(lambda name: name.split("_weeks")[0]).mean()
        tables["recipe"] = table.sort_values("mean change %")
    (folder / "tables").mkdir(exist_ok=True)
    print(f"scored on the split '{scores.split.iloc[0]}'")
    print(f"averaged over {scores.seed.nunique()} seeds")
    for name, table in tables.items():
        table.to_csv(folder / "tables" / f"{name}.csv")
        print(f"\n{name}\n{table.to_string(float_format=lambda value: f'{value:.5g}')}", NOTES.get(name, ""), sep="\n")
    if PRIMARY in mae:
        print("\nsuccess criteria", *criteria(scores, mae), sep="\n")
    if "weeks" in tables:
        print("\nsub-question 9: a significant gain needs", weeks_needed(tables["weeks"]) or "more than 8 weeks")


if __name__ == "__main__":
    main(sys.argv[1])
