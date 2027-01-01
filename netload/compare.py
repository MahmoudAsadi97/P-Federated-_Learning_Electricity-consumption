"""Statistics of the protocol: averages over the seeds, and the paired comparison of two variants.

Most functions work on one table: one row per household, one column per variant, MAE in kW averaged over the seeds.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from netload.config import GROUPS, HOUSEHOLD_LIST, PROCESSED, default_settings
from netload.evaluate import naive_table
from netload.store import load_household
from netload.windows import day_table

TIE_KW = 1e-6              # a smaller difference is rounding, not a better forecast
AGREED = ["yesterday", "same weekday last week", "7-day mean", "7-day median"]      # naive forecasts of the protocol
START = "smoothed median"  # not one of these four: every model starts here, so it shows what comes without learning


def run_folders(experiment):
    """The folders of all runs. Experiment 2 also gets its reference: FedAvg of Experiment 1 with the same seeds."""
    experiment = Path(experiment)
    runs = [settings.parent for settings in experiment.glob("*/settings.json")]
    if experiment.name == "exp2":
        seeds = {run.name.rsplit("_s", 1)[1] for run in runs}
        reference = [settings.parent for settings in (experiment.parent / "exp1").glob("fedavg_s*/settings.json")]
        runs += [run for run in reference if run.name.rsplit("_s", 1)[1] in seeds]
    return sorted(runs)


def read_scores(experiment):
    """Return the scores of all runs of an experiment, with the variant and the seed of each run.

    Stops if a run is not finished, if two processes wrote into its folder, or if a variant has fewer seeds or
    households than another: the average would look normal.
    """
    tables = []
    for folder in run_folders(experiment):
        if not (folder / "DONE").exists():
            raise FileNotFoundError(f"{folder} is not finished: start the same experiment file again")
        variant, seed = folder.name.rsplit("_s", 1)
        tables.append(pd.read_csv(folder / "households.csv").assign(variant=variant, seed=int(seed)))
        log = pd.read_csv(folder / "rounds.csv")["round"].tolist() if (folder / "rounds.csv").exists() else []
        if tables[-1].household.duplicated().any() or log != list(range(len(log))):      # each round and household once
            raise ValueError(f"two processes wrote into {folder}: delete it and start the same experiment file again")
        own = folder / "households_own_model.csv"        # gossip and hybrid: every node with its own model
        if own.exists():
            tables.append(pd.read_csv(own).assign(variant=f"{variant}_own", seed=int(seed)))
    if not tables:
        raise FileNotFoundError(f"no runs in {experiment}: start its experiment file first")
    scores = pd.concat(tables, ignore_index=True)
    counts = scores.groupby("variant")[["seed", "household"]].nunique()
    if counts.nunique().max() > 1:
        raise ValueError(f"not every variant has the same number of seeds and households:\n{counts}")
    return scores


def naive_scores(meters, split):
    """Return the scores of the naive forecasts on the same days, in the same form."""
    group, rows = pd.read_csv(HOUSEHOLD_LIST).set_index("meter").group, []
    for meter in meters:
        home = load_household(PROCESSED / "households" / f"{meter}.npz")
        days, table = day_table(home["day"], home["quarter"], home["net_kw"])
        rows += naive_table(meter, group[meter], days, table, split, default_settings()["test-period-open"])
    return pd.DataFrame(rows).rename(columns={"meter": "household", "forecast": "variant"}).assign(seed=0)


def per_household(scores, metric="mae"):
    """One row per household, one column per variant: the average over the seeds."""
    return scores.pivot_table(index="household", columns="variant", values=metric, aggfunc="mean")


def best_naive(mae):
    """Name of the agreed naive forecast with the lowest mean MAE."""
    return mae[AGREED].mean().idxmin()


def compare(one, other):
    """Is `one` better than `other`? Both hold one error per household; the comparison is paired."""
    difference = (one - other).where((one - other).abs() > TIE_KW, 0.0)
    better, worse, number = int((difference < 0).sum()), int((difference > 0).sum()), len(difference)
    low, high = binomtest(better, number).proportion_ci(method="wilson")
    p_value = wilcoxon(difference, zero_method="pratt").pvalue if better + worse else 1.0
    return {"households": number, "mean change %": 100 * (one.mean() / other.mean() - 1),
            "median change kW": difference.median(), "better": better, "equal": number - better - worse, "worse": worse,
            "better %": 100 * better / number, "from %": 100 * low, "to %": 100 * high, "p": p_value}


def holm(p_values):
    """Holm's correction for several tests: the smallest p-value times 8, the next one times 7, and so on."""
    p_values = np.asarray(p_values, dtype=float)
    order, tests = p_values.argsort(), len(p_values)
    corrected = np.empty(tests)
    corrected[order] = np.maximum.accumulate(p_values[order] * (tests - np.arange(tests))).clip(max=1)
    return corrected


def compare_groups(one, other):
    """The comparison for all households, per household type (with Holm's correction) and per attribute."""
    group = pd.read_csv(HOUSEHOLD_LIST).set_index("meter").group[one.index]
    rows = [{"group": "all households", **compare(one, other)}]
    present = [name for name in GROUPS if (group == name).any()]
    types = [{"group": name, **compare(one[group == name], other[group == name])} for name in present]
    for row, corrected in zip(types, holm([row["p"] for row in types])):
        rows.append({**row, "p corrected": corrected})
    for place, name in enumerate(("heat pump", "electric vehicle", "solar panels")):
        has_it = group.map(lambda name: GROUPS[name][place] == 1)
        for words, chosen in ((f"with {name}", has_it), (f"without {name}", ~has_it)):
            if chosen.any():
                rows.append({"group": words, **compare(one[chosen], other[chosen])})
    return pd.DataFrame(rows)


def weeks_needed(table):
    """Sub-question 9: the fewest weeks of own data with a significant gain over the shared model, or None.

    `table` has one row per number of weeks, in ascending order, with the results of `compare` and "p corrected".
    The test has two sides: a small p-value can also mean a loss. So the mean and the median must both be lower.
    """
    enough = table[(table["mean change %"] < 0) & (table["median change kW"] < 0) & (table["p corrected"] < 0.05)]
    return enough.index[0] if len(enough) else None


def converged_round(losses):
    """First round with 90% of the whole improvement, counted from round 0 (the start) to the best round."""
    losses = np.asarray(losses)
    return int(np.argmax(losses <= losses[0] - 0.9 * (losses[0] - np.nanmin(losses))))
