"""Success criterion 7 on the fake network, without Docker: only weights and summary numbers leave a client."""
import numpy as np
import pytest

import leaky
from netload.leak_check import check, newest_run
from netload.store import load_household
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


def test_one_reading_in_the_place_of_a_number_is_found(settings, tmp_path):
    run_demo(settings, tmp_path)
    file = next((tmp_path / "895/messages/1").glob("*_train.npz"))
    message = dict(np.load(file))
    message["metrics/train-seconds"] = np.float64(load_household(f"{settings['data-dir']}/processed/households/895.npz")
                                                  ["net_kw"][20_000])
    np.savez(file, **message)
    assert check_demo(settings, tmp_path)[1] == [f"household 895, {file.stem}: metrics/train-seconds is a reading"]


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
