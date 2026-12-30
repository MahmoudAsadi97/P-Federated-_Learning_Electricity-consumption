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
    """Return results/<experiment>/<run> of every run that the runner has started."""
    return sorted(path.parent for path in RESULTS.glob("*/*/settings.json"))


def collect(name, experiment):
    """Put one CSV file of all runs of an experiment below each other, with the name of the run."""
    tables = [pd.read_csv(folder / name).assign(run=folder.name) for folder in run_folders()
              if folder.parent.name == experiment and (folder / name).exists()]
    return rows(pd.concat(tables)) if tables else []


@app.get("/households")
def households():
    """Number, type, role and demo device of the 216 households."""
    return rows(pd.read_csv(HOUSEHOLD_LIST))


@app.get("/runs")
def runs():
    """Is a run running, finished or failed, and in which round is it?"""
    answer = []
    for folder in run_folders():
        settings, log = json.loads((folder / "settings.json").read_text()), folder / "rounds.csv"
        if (folder / "DONE").exists():
            state = "finished"
        elif (folder / "FAILED").exists():
            state = "failed"
        else:
            state = "running"
        answer.append({"experiment": folder.parent.name, "run": folder.name, "method": settings["method"],
                       "seed": settings["seed"], "state": state,
                       "round": len(log.read_text().splitlines()) - 2 if log.exists() else None})    # names, round 0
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
    files = [file for file in RESULTS.glob(f"*/tables/{name}.csv") if file.parts[-3] == experiment]
    return rows(pd.read_csv(files[0])) if files else []
