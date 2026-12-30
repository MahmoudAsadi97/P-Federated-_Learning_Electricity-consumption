"""Experiment files and the rule 'finished only with a marker'."""
import json
import sys
from pathlib import Path

import pytest

from netload import runner
from netload.config import ROOT


def test_every_experiment_file_can_be_read():
    counts = {path.stem: len(runner.read_runs(path, "smoke")) for path in (ROOT / "experiments").glob("*.yaml")}
    assert (counts["exp1"], counts["exp3"]) == (21, 24)
    assert counts["exp2"] in (15, 9, 5)                  # complete, with 3 settings, or with 1 seed


def test_a_rehearsal_is_the_same_experiment_with_the_test_period_closed(monkeypatch):
    path, defaults = ROOT / "experiments/exp1.yaml", {**runner.default_settings(), "test-period-open": True}
    monkeypatch.setattr(runner, "default_settings", lambda: defaults)
    final, rehearsal = runner.read_runs(path), runner.read_runs(path, "rehearsal")
    differs = {key for run in final for key in final[run] if final[run][key] != rehearsal[run][key]}
    assert list(final) == list(rehearsal) and differs == {"test-metrics", "results-dir", "shared-model"}
    assert all("/results/rehearsal/exp1/" in settings["results-dir"] for settings in rehearsal.values())


def test_flower_always_gets_the_number_of_clients():
    settings = runner.read_runs(ROOT / "experiments/dry_run.yaml")["fedavg_lr0.5_s1"]
    command = runner.command(settings)
    assert command[:2] == ["flwr", "run"] and command[5].startswith("num-supernodes=160 client-resources-num-cpus=1")
    assert "learning-rate=0.5" in command[-1] and 'optimizer="sgd"' in command[-1]


@pytest.mark.parametrize("processors, gigabytes, expected", [(4, 16, 4), (16, 8, 7), (8, 4, 1), (4, 2, 1)])
def test_the_client_processes_fit_in_the_memory(processors, gigabytes, expected, monkeypatch):
    monkeypatch.setattr(runner.os, "cpu_count", lambda: processors)
    monkeypatch.setattr(runner.os, "sysconf", {"SC_PAGE_SIZE": 2**30, "SC_PHYS_PAGES": gigabytes}.get)
    assert runner.processes() == expected


@pytest.mark.parametrize("line", ["learning_rate: 0.1", "learning-rate: 1e-3"])
def test_a_wrong_name_or_a_number_read_as_text_is_refused(line, tmp_path):
    (tmp_path / "typo.yaml").write_text(f"seeds: [1]\nruns:\n  a: {{{line}}}\n")
    with pytest.raises(ValueError, match="check"):
        runner.read_runs(tmp_path / "typo.yaml")


def test_an_experiment_file_cannot_open_the_test_period(tmp_path):
    (tmp_path / "early.yaml").write_text("seeds: [1]\nruns:\n  a: {test-metrics: true, test-period-open: true}\n")
    with pytest.raises(PermissionError, match="pyproject.toml"):
        runner.read_runs(tmp_path / "early.yaml")


def test_a_second_clone_runs_its_own_code(settings, monkeypatch):
    """The runner of a clone must not start the code of the clone that is installed in the environment."""
    monkeypatch.setattr(runner, "command", lambda _: [sys.executable, "-c", "import os; print(os.getcwd())"])
    folder = Path(settings["results-dir"])
    for method, start in (("local", ROOT), ("gossip", ROOT), ("fedavg", ROOT.anchor)):
        runner.run({**settings, "method": method})
        assert (folder / "log.txt").read_text().strip() == str(start)
    assert "code" in json.loads((folder / "settings.json").read_text())


def test_the_runner_also_works_without_git(monkeypatch):
    monkeypatch.setenv("PATH", "")                       # as in the containers of the demo
    assert runner.code_version() == "unknown"


def test_a_run_without_a_marker_is_not_finished(settings, monkeypatch):
    monkeypatch.setattr(runner, "command", lambda _: [sys.executable, "-c", "print('ends normally')"])
    assert not runner.run(settings) and runner.state(settings) == "missing"


def test_a_failed_flower_run_says_what_to_try(monkeypatch, capsys):
    for file, hint in (("exp1", True), ("model_study", False)):              # the model study does not use Flower
        monkeypatch.setattr(sys, "argv", ["runner", str(ROOT / f"experiments/{file}.yaml"), "--smoke"])
        monkeypatch.setattr(runner, "run", lambda _: False)
        monkeypatch.setattr(runner, "state", lambda _: "missing")
        with pytest.raises(SystemExit) as stop:
            runner.main()
        assert stop.value.code == 1 and ("pkill -f flower-superlink" in capsys.readouterr().out) == hint


def test_a_finished_run_with_other_settings_is_not_accepted(settings):
    folder = Path(settings["results-dir"])
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps(settings))
    (folder / "DONE").touch()
    assert runner.state(settings) == runner.state({**settings, "test-period-open": True}) == "finished"
    assert "OTHER SETTINGS" in runner.state({**settings, "learning-rate": 0.5})


def test_a_run_made_from_an_older_shared_model_is_not_accepted(settings, monkeypatch, tmp_path):
    folder, model = Path(settings["results-dir"]), tmp_path / "model.pt"
    model.write_bytes(b"first version")
    settings["shared-model"] = str(model)
    monkeypatch.setattr(runner, "command", lambda _: [sys.executable, "-c", f"open(r'{folder / 'DONE'}', 'w')"])
    assert runner.run(settings) and runner.state(settings) == "finished"
    model.write_bytes(b"the shared run was repeated")
    assert "SHARED MODEL" in runner.state(settings)


def test_modules_that_changed_after_a_run_are_named(settings, monkeypatch):
    monkeypatch.setattr(runner, "command", lambda _: [sys.executable, "-c", "pass"])
    runner.run(settings)
    assert runner.changed_modules(settings["results-dir"]) == []
    now = {**runner.modules(), "gossip.py": "another version"}
    monkeypatch.setattr(runner, "modules", lambda: now)
    assert runner.changed_modules(settings["results-dir"]) == ["gossip.py"]
