"""Success criterion 8 in words:  python scripts/check_pis.py      (after a run of experiments/demo_pi.yaml)

Every Raspberry Pi writes its own log.csv. Copy its folder out/<household> to this PC first, see docs/installation.md.
"""
import json
import sys

import pandas as pd

from netload.config import HOUSEHOLD_LIST, ROOT

RUN = ROOT / "results/demo_pi/containers_and_pis_s1"
ROUNDS, SECONDS = 5, 180   # the contract: 5 rounds in a row, and a round takes under 3 minutes
MEGABYTES = 953            # and the memory stays under 1 GB; the log counts in units of 1024 x 1024 bytes


def check_pis(rounds, clients, logs):
    """Return {sentence: True or False}. `rounds` is rounds.csv of the run, `logs` the log.csv of each Pi (or None)."""
    rounds = rounds[rounds["round"] > 0]                                  # round 0 only scores the start
    together = (rounds[["trained", "scored"]] == clients).all(axis=1)     # the server does not count a late answer
    facts = {f"{together.sum()} of {len(rounds)} rounds with all {clients} clients, "
             f"{ROUNDS} needed": len(rounds) >= ROUNDS and together.all(),
             f"slowest round {rounds.seconds.max():.0f} s, limit {SECONDS}": rounds.seconds.max() < SECONDS}
    for name, log in logs.items():
        if log is None:
            facts[f"{name}: no log.csv, copy its folder to out/"] = False
            continue
        log = log[log.run == log.run.iloc[-1]]                            # its newest run
        training, memory = log[log.message.str.endswith("_train")], log["memory-mb"].max()
        facts[f"{name}: trained {len(training)} times, {training.seconds.mean():.1f} s each"] = (
            len(training) == len(rounds))
        facts[f"{name}: highest memory {memory} MB, limit {MEGABYTES}"] = memory < MEGABYTES
    return facts


if __name__ == "__main__":
    homes = pd.read_csv(HOUSEHOLD_LIST, index_col="demo").meter
    files = {f"{name} (household {meter})": ROOT / f"out/{meter}/log.csv" for name, meter in homes.items()
             if str(name).startswith("pi-")}
    result = check_pis(pd.read_csv(RUN / "rounds.csv"), json.loads((RUN / "settings.json").read_text())["clients"],
                       {name: pd.read_csv(file) if file.exists() else None for name, file in files.items()})
    print(*(f"{'yes' if good else 'NO ':3}  {sentence}" for sentence, good in result.items()), sep="\n")
    print("criterion 8:", "passed" if all(result.values()) else "NOT passed")
    sys.exit(0 if all(result.values()) else 1)
