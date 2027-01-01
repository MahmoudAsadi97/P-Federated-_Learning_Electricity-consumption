"""The API and its rule: no path answers with 8 or more readings in a row."""
import json
import os
import shutil

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api                                           # web/api.py
from netload.leak_check import fingerprints
from netload.store import household_files, load_household
from test_federated import run_server


def readings_in(answer, readings):
    """Return the columns of an answer that contain readings. An answer must be a flat table."""
    table = pd.DataFrame(answer)
    assert not table.map(lambda value: isinstance(value, (list, dict))).any(axis=None), "a list inside a row"
    return [name for name in table if fingerprints(table[name]) & readings]


@pytest.fixture
def client(settings, invented, tmp_path, monkeypatch):
    """The API on a results folder with one finished run of the 8 invented households."""
    folder = tmp_path / "results/demo/containers_s1"
    settings = {**settings, "results-dir": str(folder)}
    run_server(settings, seed=1)
    (folder / "settings.json").write_text(json.dumps(settings))
    (folder.parent / "tables").mkdir()
    (folder.parent / "tables/overall.csv").write_text("variant,mae,better than naive %\nfedavg,0.5,60.0\n")
    monkeypatch.setattr(api, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(api, "HOUSEHOLD_LIST", invented / "households.csv")
    return TestClient(api.app)


def test_no_answer_contains_readings(client, settings):
    homes = [load_household(file) for file in household_files("federation", settings["data-dir"])]
    readings = set().union(*(fingerprints(sign * home["net_kw"]) for home in homes for sign in (1, -1)))
    paths = list(client.get("/openapi.json").json()["paths"])
    assert paths == ["/households", "/runs", "/rounds", "/scores", "/table"]        # add a new path here as well
    for path in paths:
        answer = client.get(path).json()
        assert answer and readings_in(answer, readings) == [], path
    leak = [{"hour": hour, "kw": float(kw)} for hour, kw in enumerate(homes[0]["net_kw"][960:1056])]
    assert readings_in(leak, readings) == ["kw"]                          # the check would find them


def test_the_status_of_a_run(client, tmp_path):
    folder = tmp_path / "results/demo/containers_s1"
    best = int(pd.read_csv(folder / "rounds.csv")["val-loss"].argmin())
    assert client.get("/runs").json() == [{"experiment": "demo", "run": "containers_s1", "method": "fedavg", "seed": 1,
                                           "clients": 8, "state": "finished", "round": 2, "rounds": 2,
                                           "best round": best, "scored days": "report"}]
    (folder / "DONE").unlink()
    assert client.get("/runs").json()[0]["state"] == "running"
    (folder / "FAILED").touch()
    assert client.get("/runs").json()[0]["state"] == "failed"


def test_the_newest_run_comes_first_and_a_rehearsal_is_found(client, tmp_path):
    results = tmp_path / "results"
    shutil.copytree(results / "demo", results / "rehearsal/exp1")
    for folder, seconds in (("demo", 1000), ("rehearsal/exp1", 2000)):             # the rehearsal started later
        os.utime(results / folder / "containers_s1/settings.json", (seconds, seconds))
    assert [run["experiment"] for run in client.get("/runs").json()] == ["rehearsal/exp1", "demo"]
    for path in ("/rounds", "/scores", "/table"):
        assert client.get(path, params={"experiment": "rehearsal/exp1"}).json() == client.get(path).json() != [], path


def test_nobody_can_ask_for_a_table_outside_the_results(client, tmp_path):
    (tmp_path / "private/tables").mkdir(parents=True)
    (tmp_path / "private/tables/overall.csv").write_text("secret\n1\n")
    for experiment in ("../private", str(tmp_path / "private"), "demo/../../private"):
        assert client.get("/table", params={"experiment": experiment}).json() == [], experiment
