"""Success criterion 7 on the fake network, without Docker: only weights and summary numbers leave a client."""
import os
import resource
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import leaky
from netload import config
from netload.leak_check import check, fingerprints, newest_run
from netload.recorder import peak_memory_mb
from netload.store import load_household
from netload.windows import day_table
from test_federated import run_server


def run_demo(settings, out, **grid):
    """Run 3 rounds with 8 clients that record their messages in `out`."""
    run_server({**settings, "demo": True, "num-server-rounds": 3}, seed=1, out=out, **grid)


def check_demo(settings, out):
    """Return the number of messages per household and the problems that the leak check finds."""
    return check(out, newest_run(out), f"{settings['data-dir']}/processed/households")


def test_every_answer_is_recorded_and_clean(settings, tmp_path):
    run_demo(settings, tmp_path)
    numbers, problems = check_demo(settings, tmp_path)
    assert problems == []
    assert list(numbers.values()) == [1 + 4 + 3 + 1] * 8     # who are you, 4 validations, 3 trainings, the final scores


def test_a_container_keeps_a_log_and_its_own_forecast(settings, tmp_path, monkeypatch):
    run_demo(settings, tmp_path)
    log, kept = pd.read_csv(tmp_path / "895/log.csv"), np.load(tmp_path / "895/forecast.npz")
    assert len(log) == 9 and log.seconds.between(0, 600).all()
    own_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024           # plus the two processes above it
    assert log["memory-mb"].between(0.5 * own_mb, own_mb + 10_000).all()
    with monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: 1)           # the first process of a container has no parent
        assert peak_memory_mb() > 0

    home = load_household(f"{settings['data-dir']}/processed/households/895.npz")
    days, table = day_table(home["day"], home["quarter"], home["net_kw"])
    rows = np.searchsorted(days, kept["dates"])
    assert np.allclose(kept["actual"], table[rows], atol=1e-4)
    assert np.allclose(kept["naive"], [np.median(table[row - 7: row], axis=0) for row in rows], atol=1e-4)
    scores = pd.read_csv(Path(settings["results-dir"]) / "households.csv").set_index("household")
    assert np.abs(kept["forecast"] - kept["actual"]).mean() == pytest.approx(scores.mae[895], rel=1e-4)


def test_the_smallest_copy_that_is_found_has_8_readings_with_4_different_values():
    readings = np.array([0.0, 2, 3, 4, 4, 4, 4, 4, 9, 9])
    assert fingerprints(0.3 * readings[:8]) & fingerprints(readings)
    assert not fingerprints(readings[:7]) and not fingerprints(readings[2:]) and not fingerprints(np.zeros(8))


def test_one_reading_in_the_place_of_a_number_is_found(settings, tmp_path):
    run_demo(settings, tmp_path)
    file = next((tmp_path / "895/messages/1").glob("*_train.npz"))
    message = dict(np.load(file))
    message["metrics/train-seconds"] = np.float64(load_household(f"{settings['data-dir']}/processed/households/895.npz")
                                                  ["net_kw"][20_000])
    np.savez(file, **message)
    assert check_demo(settings, tmp_path)[1] == [f"household 895, {file.stem}: metrics/train-seconds is a reading"]


def test_the_program_fails_after_a_problem_and_without_messages(settings, tmp_path, monkeypatch, capsys):
    run_demo(settings, tmp_path / "out")
    messages = tmp_path / "out/895/messages"
    for household in (tmp_path / "out").iterdir():       # an older run without messages
        (household / "messages/9").mkdir()
        os.utime(household / "messages/9", (0, 0))
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "PROCESSED", Path(settings["data-dir"]) / "processed")
    monkeypatch.delitem(sys.modules, "netload.leak_check")                       # `start` loads it again, as a program
    capsys.readouterr()

    def start(*run):
        monkeypatch.setattr(sys, "argv", ["leak_check", *run])
        with pytest.raises(SystemExit) as stop:
            runpy.run_module("netload.leak_check", run_name="__main__")
        return stop.value.code, capsys.readouterr().out

    code, text = start()                                 # the newest run
    assert code == 0 and text.startswith("run 1: 72 messages checked, 0 problems\nmessages per household")
    assert start("9")[0] == 1
    np.savez(next((messages / "1").glob("*_train.npz")), readings=np.arange(96))
    assert start()[0] == 1


def test_a_leaky_client_makes_the_check_fail(settings, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(leaky, "LEAKY_HOUSEHOLD", 895)
    with pytest.raises(Exception, match="replies"):  # the extra record of round 3 also stops the run
        run_demo(settings, tmp_path, app=leaky.app)
    _, problems = check_demo(settings, tmp_path)
    assert problems == ["household 895, 002_train: arrays/output.bias contains readings",
                        "household 895, 006_train: debug/sample (96,) is not allowed",
                        "household 895, 006_train: debug/sample contains readings"]
    own_note = (tmp_path / "895/messages/1/004_train_error.txt").read_text()
    assert "cannot train on [" in own_note           # the text with readings stays in the client's own folder
    assert "the client failed, the reason is in its own folder" in capsys.readouterr().out
