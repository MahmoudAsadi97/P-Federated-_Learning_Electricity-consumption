"""Experiment files and the rule 'finished only with a marker'."""
import json
import os
import subprocess
import sys
import time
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
    assert final["finetune_all_s2"]["shared-model"] == final["fedavg_s2"]["results-dir"] + "/model.pt"
    assert not final["fedavg_s2"]["shared-model"]                                # FedAvg starts from new weights
    defaults["test-period-open"] = False
    with pytest.raises(PermissionError):
        runner.read_runs(path)                           # it asks for test metrics: refused before the first run


def test_flower_always_gets_the_number_of_clients():
    settings = runner.read_runs(ROOT / "experiments/exp2.yaml", "rehearsal")["part0.1_s1"]
    command = runner.command(settings)
    assert command[:2] == ["flwr", "run"] and command[5].startswith("num-supernodes=160 client-resources-num-cpus=1")
    assert "participation=0.1" in command[-1] and 'optimizer="sgd"' in command[-1]


@pytest.mark.parametrize("module, methods", [("gossip", ["gossip", "hybrid", "fedavg-plain"]),
                                             ("variants", ["local", "centralised", "finetune", "newcomer"])])
def test_every_other_method_starts_its_own_module(module, methods, settings):
    for method in methods:
        command = runner.command({**settings, "method": method})
        assert command[1:] == ["-m", f"netload.{module}", settings["results-dir"]]


@pytest.mark.parametrize("processors, gigabytes, expected", [(4, 16, 4), (16, 8, 7), (8, 4, 1), (4, 2, 1)])
def test_the_client_processes_fit_in_the_memory(processors, gigabytes, expected, monkeypatch):
    monkeypatch.setattr(runner.os, "cpu_count", lambda: processors)
    monkeypatch.setattr(runner.os, "sysconf", {"SC_PAGE_SIZE": 2**30, "SC_PHYS_PAGES": gigabytes}.get)
    assert runner.processes() == expected


@pytest.mark.parametrize("line", ["learning_rate: 0.1", "learning-rate: 1e-3", "method: centralized", "model: MLP",
                                  "role: development households", "optimizer: Adam", "finetune-layers: last"])
def test_a_typing_mistake_in_an_experiment_file_is_refused(line, tmp_path):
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


def test_a_run_knows_its_commit_and_also_works_without_git(monkeypatch, tmp_path):
    git = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True)
    monkeypatch.chdir(tmp_path)                          # also when it is started in another folder
    assert runner.code_version() == (git.stdout.strip() or "unknown")
    monkeypatch.setenv("PATH", "")                       # as in the containers of the demo
    assert runner.code_version() == "unknown"


def test_a_run_without_a_marker_is_not_finished(settings, monkeypatch):
    monkeypatch.setattr(runner, "command", lambda _: [sys.executable, "-c", "import sys; sys.stderr.write('a reason')"])
    assert not runner.run(settings) and runner.state(settings) == "missing"
    folder = Path(settings["results-dir"])
    assert (folder / "log.txt").read_text() == "a reason" and (folder / "FAILED").exists()


def test_a_failed_flower_run_says_what_to_try(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)        # not in the real results/, where a runner can be at work
    for file, hint in (("exp1", True), ("model_study", False), ("demo", False)):         # no Flower; in a container
        monkeypatch.setattr(sys, "argv", ["runner", str(ROOT / f"experiments/{file}.yaml"), "--smoke"])
        monkeypatch.setattr(runner, "run", lambda _: False)
        monkeypatch.setattr(runner, "state", lambda _: "missing")
        with pytest.raises(SystemExit) as stop:
            runner.main()
        assert stop.value.code == 1 and ("pkill -f flower-superlink" in capsys.readouterr().out) == hint


def test_the_options_and_the_line_of_a_finished_run(monkeypatch, capsys, tmp_path):
    (tmp_path / "small.yaml").write_text("seeds: [1]\nruns:\n  a: {method: local}\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)        # the folder results/ goes there too
    monkeypatch.setattr(runner, "modules", lambda: {"gossip.py": "new"})
    folder, summary = tmp_path / "results/rehearsal/small/a_s1", {}

    def finished_run(settings):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "settings.json").write_text(json.dumps({**settings, "modules": {"gossip.py": "old"}}))
        (folder / "results.json").write_text(json.dumps(summary))
        return True

    def start(*options):
        monkeypatch.setattr(sys, "argv", ["runner", str(tmp_path / "small.yaml"), *options])
        with pytest.raises(SystemExit) as stop:
            runner.main()
        return stop.value.code, capsys.readouterr().out

    monkeypatch.setattr(runner, "run", finished_run)
    assert start("--list") == (1, f"a_s1: missing {tmp_path / 'results/small/a_s1'}\n")
    assert start("--rehearsal", "--list") == (1, f"a_s1: missing {folder}\n")
    assert not folder.exists()                           # --list starts nothing
    summary |= {"split": "report", "means": {"mae": 0.5}, "best": {"round": 4}}
    code, text = start("--rehearsal")
    assert code == 0 and text.startswith("a_s1: finished, mean MAE 0.5000 kW, best round 4 of 600, 0 s\n")
    assert "Changed after these runs: gossip.py." in text
    summary |= {"split": "test"}
    assert start("--rehearsal")[1].startswith("a_s1: finished, best round 4 of 600, 0 s\n")       # no test score


def test_a_second_runner_on_the_same_experiment_stops_at_once(monkeypatch, tmp_path):
    (tmp_path / "small.yaml").write_text("seeds: [1]\nruns:\n  a: {method: local}\n")
    started = []
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "run", lambda settings: started.append(settings["results-dir"]))

    def start(*options):
        monkeypatch.setattr(sys, "argv", ["runner", str(tmp_path / "small.yaml"), *options])
        with pytest.raises(SystemExit) as stop:
            runner.main()
        return stop.value.code

    lock = tmp_path / "results/small/runner.lock"
    lock.parent.mkdir(parents=True)
    work = f"import fcntl; f = open({str(lock)!r}, 'w'); fcntl.lockf(f, fcntl.LOCK_EX); print(flush=True); input()"
    with subprocess.Popen([sys.executable, "-c", work], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as other:
        other.stdout.readline()                          # from now on the other one is working
        assert start().startswith("Another runner is working on") and not started
        assert start("--list") == 1 and not started      # looking is allowed,
        assert start("--smoke") == 1 and len(started) == 1                   # and so is the small version of the file
        other.communicate(b"\n")
    assert start() == 1 and len(started) == 2            # the other one has ended


def test_kill_does_not_leave_a_training_behind(tmp_path):
    (tmp_path / "small.yaml").write_text("seeds: [1]\nruns:\n  a: {method: local}\n")
    training = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
    work = (f"import sys; from pathlib import Path; from netload import runner; runner.ROOT = Path({str(tmp_path)!r}); "
            f"runner.command = lambda settings: [sys.executable, '-c', {training!r}]; runner.main()")
    log = tmp_path / "results/small/a_s1/log.txt"
    with subprocess.Popen([sys.executable, "-c", work, str(tmp_path / "small.yaml")], cwd=ROOT) as runs:
        while runs.poll() is None and not (log.exists() and log.read_text().strip()):
            time.sleep(0.05)
        runs.terminate()                                 # the same as `kill` in a terminal
    with pytest.raises(ProcessLookupError):              # still there, it would write into the folder of the next run
        for _ in range(200):                             # on a busy computer it takes a moment until it is gone
            os.kill(int(log.read_text()), 0)
            time.sleep(0.05)


def test_a_finished_run_with_other_settings_is_not_accepted(settings):
    folder = Path(settings["results-dir"])
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps(settings))
    (folder / "DONE").touch()
    assert runner.state(settings) == runner.state({**settings, "test-period-open": True}) == "finished"
    assert "OTHER SETTINGS" in runner.state({**settings, "learning-rate": 0.5})


def test_a_setting_that_a_run_does_not_use_does_not_ask_to_repeat_it(settings):
    folder = Path(settings["results-dir"])
    folder.mkdir()
    (folder / "DONE").touch()
    for method, answer in (("fedavg", "finished"), ("newcomer", "made with OTHER SETTINGS, delete to repeat")):
        used = {**settings, "method": method}
        (folder / "settings.json").write_text(json.dumps(used))
        assert runner.state({**used, "round-timeout": 80, "wait-seconds": 5}) == "finished"       # for the demo
        assert runner.state({**used, "newcomer-epochs": used["newcomer-epochs"] + 1}) == answer   # for new households


def test_a_run_made_from_an_older_shared_model_is_not_accepted(settings, monkeypatch, tmp_path):
    folder, model = Path(settings["results-dir"]), tmp_path / "model.pt"
    model.write_bytes(b"first version")
    settings["shared-model"] = str(model)
    monkeypatch.setattr(runner, "command", lambda _: [sys.executable, "-c", f"open(r'{folder / 'DONE'}', 'w')"])
    assert runner.run(settings) and runner.state(settings) == "finished" and not (folder / "FAILED").exists()
    model.write_bytes(b"the shared run was repeated")
    assert "SHARED MODEL" in runner.state(settings)


def test_modules_that_changed_after_a_run_are_named(settings, monkeypatch):
    monkeypatch.setattr(runner, "command", lambda _: [sys.executable, "-c", "pass"])
    runner.run(settings)
    assert runner.changed_modules(settings["results-dir"]) == []
    now = {**runner.modules(), "gossip.py": "another version"}
    monkeypatch.setattr(runner, "modules", lambda: now)
    assert runner.changed_modules(settings["results-dir"]) == ["gossip.py"]
