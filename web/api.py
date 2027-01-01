"""Read-only API: household list, status of the runs and their results. It has no access to household files."""
import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI

RESULTS = Path(os.environ.get("RESULTS_FOLDER", "results"))
HOUSEHOLD_LIST = Path(os.environ.get("HOUSEHOLD_LIST", "data/households.csv"))
app = FastAPI(title="Net load")


def rows(frame):
    """Turn a table into a list of rows; an empty cell becomes null."""
    return json.loads(frame.to_json(orient="records"))


def run_folders():
    """Return {folder: experiment} of every run that the runner has started, the newest run first.

    The name of an experiment is its path in results/, for example "demo", "exp1" or "rehearsal/exp1".
    """
    files = [*RESULTS.glob("*/*/settings.json"), *RESULTS.glob("*/*/*/settings.json")]
    files.sort(key=lambda file: file.stat().st_mtime, reverse=True)
    return {file.parent: file.parents[1].relative_to(RESULTS).as_posix() for file in files}


def collect(name, experiment):
    """Put one CSV file of all runs of an experiment below each other, with the name of the run."""
    tables = [pd.read_csv(folder / name).assign(run=folder.name) for folder, its_experiment in run_folders().items()
              if its_experiment == experiment and (folder / name).exists()]
    return rows(pd.concat(tables)) if tables else []


@app.get("/households")
def households():
    """Number, type, role and demo device of the 216 households."""
    return rows(pd.read_csv(HOUSEHOLD_LIST))


@app.get("/runs")
def runs():
    """Is a run running, finished or failed, in which round is it, and which round and days gave its scores?"""
    answer = []
    for folder, experiment in run_folders().items():
        settings, log = json.loads((folder / "settings.json").read_text()), folder / "rounds.csv"
        state, facts = "running", {}
        if (folder / "DONE").exists():
            state, facts = "finished", json.loads((folder / "results.json").read_text())
        elif (folder / "FAILED").exists():
            state = "failed"
        with_rounds = settings["method"] in ("fedavg", "fedavg-plain", "gossip", "hybrid")
        answer.append({"experiment": experiment, "run": folder.name, "method": settings["method"],
                       "seed": settings["seed"], "clients": settings["clients"], "state": state,
                       "round": len(log.read_text().splitlines()) - 2 if log.exists() else None,     # names, round 0
                       "rounds": settings["num-server-rounds"] if with_rounds else None,
                       "best round": facts.get("best", {}).get("round"), "scored days": facts.get("split")})
    return answer


@app.get("/rounds")
def rounds(experiment: str = "demo"):
    """Losses, seconds and megabytes of every round of every run of one experiment."""
    return collect("rounds.csv", experiment)


@app.get("/scores")
def scores(experiment: str = "demo"):
    """Error measures of every household for every finished run of one experiment."""
    return collect("households.csv", experiment)


@app.get("/table")
def table(experiment: str = "demo", name: Literal["overall", "mae_per_type"] = "overall"):
    """A table of scripts/tables.py: all variants and the naive forecasts, for all households or per type."""
    if experiment not in run_folders().values():          # so nobody can ask for a file outside results/
        return []
    file = RESULTS / experiment / "tables" / f"{name}.csv"
    return rows(pd.read_csv(file)) if file.exists() else []
