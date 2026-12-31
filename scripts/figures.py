"""The figures of one experiment:  python scripts/figures.py results/exp1      (after scripts/tables.py)"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

from netload.compare import START, best_naive, naive_scores, per_household, read_scores, run_folders
from netload.config import GROUPS, HOUSEHOLD_LIST

matplotlib.use("Agg")                    # draw into files, without a screen
import matplotlib.pyplot as plt          # noqa: E402

# colours that stay different for colour-blind readers; a variant has the same colour in every figure
COLOURS = {"fedavg": "#257de0", "fedavg_plain": "#257de0", "gossip": "#f47230", "hybrid": "#00b894",
           START: "#8c8c8c", "local": "#f2a600", "finetune_all": "#008a17"}
OTHER_COLOURS = ["#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]        # for the runs of Experiment 2


def loss_curves(folder):
    """Validation loss per round and per gigabyte sent, averaged over the seeds, for every variant that has rounds."""
    logs = [pd.read_csv(run / "rounds.csv").assign(variant=run.name.rsplit("_s", 1)[0])
            for run in run_folders(folder) if (run / "rounds.csv").exists()]
    logs = pd.concat([log for log in logs if "megabytes" in log])
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    others = iter(OTHER_COLOURS)
    for variant, log in logs.groupby("variant"):
        curve, colour = log.groupby("round")[["val-loss", "megabytes"]].mean(), COLOURS.get(variant) or next(others)
        left.plot(curve.index, curve["val-loss"], label=variant, color=colour)
        right.plot(curve.megabytes.cumsum()[1:] / 1000, curve["val-loss"][1:], color=colour)     # round 0 sends nothing
    left.set(xlabel="round", ylabel="validation loss (scaled)", title=f"Round 0 is the {START}")
    right.set(xlabel="gigabytes sent so far (each step is ten times more)", xscale="log", title="The same, by traffic")
    left.legend(frameon=False)
    return figure


def type_name(group):
    """English name of a household type of Fluvius, for example "heat pump + solar"."""
    parts = [name for name, has_it in zip(("heat pump", "EV", "solar"), GROUPS[group]) if has_it]
    return " + ".join(parts) or "none of these"


def gain_per_type(mae, best):
    """Mean MAE of four forecasts against the best naive forecast, per household type; the tables show all variants."""
    group = pd.read_csv(HOUSEHOLD_LIST).set_index("meter").group[mae.index]
    means = mae.groupby(group, sort=False).mean()
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for variant in (START, "local", "fedavg", "finetune_all"):
        change = 100 * (means[variant] / means[best] - 1)
        axis.plot(change, [type_name(name) for name in means.index], "o", markersize=9, markeredgecolor="white",
                  color=COLOURS[variant], label=variant)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.invert_yaxis()
    axis.set_xlabel(f"change in mean MAE against the {best} (%): left of 0 is better")
    axis.legend(loc="lower center", bbox_to_anchor=(0.4, 1), ncols=4, frameon=False)
    return figure


def weeks_of_data(mae):
    """Experiment 3: change in MAE against the shared model for 1 to 8 weeks of own data."""
    weeks = sorted(name for name in mae if name.startswith("weeks"))
    change = 100 * (mae[weeks].div(mae.weeks1, axis=0) - 1)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.boxplot(change, tick_labels=[name[5:] for name in weeks])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(xlabel="weeks of own data", ylabel="change in MAE per household (%)", title="Against the shared model")
    return figure


def main(folder):
    """Draw every figure that fits the runs in this folder."""
    folder = Path(folder)
    scores = read_scores(folder)
    naive = naive_scores(sorted(scores.household.unique()), scores.split.iloc[0])
    mae = per_household(pd.concat([scores, naive]))
    figures = {}
    if any("megabytes" in log.read_text()[:200] for log in folder.glob("*/rounds.csv")):
        figures["loss_curves"] = loss_curves(folder)
    if "finetune_all" in mae:
        figures["gain_per_type"] = gain_per_type(mae, best_naive(mae))
    if "weeks1" in mae:
        figures["weeks_of_data"] = weeks_of_data(mae)
    (folder / "figures").mkdir(exist_ok=True)
    for name, figure in figures.items():
        figure.tight_layout()
        figure.savefig(folder / "figures" / f"{name}.png", dpi=200)
        print(folder / "figures" / f"{name}.png")


if __name__ == "__main__":
    main(sys.argv[1])
