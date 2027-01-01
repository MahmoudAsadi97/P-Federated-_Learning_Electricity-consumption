"""Run one experiment file: one run after the other; finished runs are skipped, failed runs are repeated next time.

python -m netload.runner experiments/exp1.yaml               run everything that is not finished
python -m netload.runner experiments/exp1.yaml --smoke       the same runs, small: 8 households, 3 rounds
python -m netload.runner experiments/exp1.yaml --rehearsal   the same runs, complete, without the test period
python -m netload.runner experiments/exp1.yaml --list        only show what is finished
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from netload.config import DATA, ROOT, default_settings
from netload.evaluate import choose_and_score

CHANGES = {               # what the options change; their results go to results/smoke and results/rehearsal
    "": {},
    "smoke": {"clients": 8, "num-server-rounds": 3, "max-epochs": 3, "average-every": 2, "test-metrics": False},
    "rehearsal": {"test-metrics": False},
}
CHOICES = {               # the words that these settings accept: a typing mistake must not train something else
    "method": ("fedavg", "fedavg-plain", "gossip", "hybrid", "local", "centralised", "finetune", "newcomer"),
    "model": ("linear", "mlp", "cnn", "gru"),
    "role": ("federation", "new", "development"),
    "optimizer": ("sgd", "adam"),
    "finetune-layers": ("all", "output"),
}


def read_runs(path, option=""):
    """Return {run name: settings} for every seed and every run of an experiment file."""
    plan, defaults = yaml.safe_load(Path(path).read_text()), default_settings()
    folder = ROOT / "results" / option / Path(path).stem
    runs = {}
    for seed in plan["seeds"]:
        for name, own_changes in plan["runs"].items():
            changes = dict(plan.get("settings") or {})   # what the file changes for all its runs,
            changes.update(own_changes)                  # then what it changes for this run,
            changes.update(CHANGES[option])              # then what --smoke or --rehearsal changes
            if "test-period-open" in changes:
                raise PermissionError(f"{name}: only pyproject.toml opens the test period, not an experiment file")
            for key, value in changes.items():
                if key not in defaults:
                    raise ValueError(f"{name}: check '{key}', there is no setting with this name")
                if isinstance(value, str) != isinstance(defaults[key], str):
                    raise ValueError(f"{name}: check '{key}: {value}', is it a number? (write 0.001, not 1e-3)")
            settings = {**defaults, **changes, "seed": seed, "data-dir": str(DATA),
                        "results-dir": str(folder / f"{name}_s{seed}")}
            for key, words in CHOICES.items():
                if settings[key] not in words:
                    raise ValueError(f"{name}: check '{key}: {settings[key]}', it must be one of {', '.join(words)}")
            if settings["shared-model"]:                 # the name of a run becomes the path of its model
                settings["shared-model"] = str(folder / f"{settings['shared-model']}_s{seed}" / "model.pt")
            choose_and_score(settings)                   # stops here if test metrics are asked too early
            runs[f"{name}_s{seed}"] = settings
    return runs


def processes():
    """Return how many clients may compute at the same time: one per processor, if the memory is enough for all.

    One client process needs up to 0.7 GB; 3 GB stay free for Flower itself and for the rest of the system.
    """
    gigabytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return max(1, min(os.cpu_count(), int((gigabytes - 3) / 0.7)))


def command(settings):
    """Return the command of one run: Flower for fedavg, plain PyTorch for all other methods."""
    if settings["method"] == "fedavg":
        clients = f"num-supernodes={settings['clients']} client-resources-num-cpus=1 init-args-num-cpus={processes()}"
        run_config = " ".join(f"{key}={json.dumps(value)}" for key, value in settings.items())
        return ["flwr", "run", str(ROOT), "--stream", "--federation-config", clients, "--run-config", run_config]
    module = "netload.gossip" if settings["method"] in ("gossip", "hybrid", "fedavg-plain") else "netload.variants"
    return [sys.executable, "-m", module, settings["results-dir"]]


def code_version():
    """Return the commit of this project, with '-dirty' if a file was changed after it."""
    if not shutil.which("git"):                          # for example in a container
        return "unknown"
    answer = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True)
    return answer.stdout.strip() or "unknown"


def fingerprint(file):
    """Return a short code that changes when the file changes; empty if there is no such file."""
    exists = file and Path(file).exists()
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()[:12] if exists else ""


def modules():
    """Return the fingerprint of every module of this package."""
    return {path.name: fingerprint(path) for path in sorted((ROOT / "netload").glob("*.py"))}


def changed_modules(folder):
    """Return the modules that are different now from what a run has used."""
    used = json.loads((Path(folder) / "settings.json").read_text()).get("modules", {})
    return [name for name, code in modules().items() if used.get(name, code) != code]


def run(settings):
    """Start one run and wait for it; return True only if its marker exists afterwards."""
    folder = Path(settings["results-dir"])
    shutil.rmtree(folder, ignore_errors=True)            # nothing of an earlier attempt stays behind
    folder.mkdir(parents=True)
    facts = {"code": code_version(), "modules": modules(), "started-from": fingerprint(settings["shared-model"])}
    (folder / "settings.json").write_text(json.dumps({**settings, **facts}, indent=1))
    os.environ.setdefault("FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION", "1")
    # Every run uses the code of this project. Flower still starts in "/": its clients would first look for code in the
    # start folder, and its background process fails every later run when somebody deletes the folder it started in.
    start = ROOT.anchor if settings["method"] == "fedavg" else ROOT
    with open(folder / "log.txt", "w") as log:
        subprocess.run(command(settings), cwd=start, stdout=log, stderr=subprocess.STDOUT)
    finished = (folder / "DONE").exists()
    if not finished:
        (folder / "FAILED").touch()                      # only for the dashboard
    return finished


def state(settings):
    """Return 'finished', 'missing', or a warning if a finished run does not belong to these settings any more."""
    folder = Path(settings["results-dir"])
    if settings["demo"] or not (folder / "DONE").exists():
        return "missing"                                 # a demo starts again every time
    used = json.loads((folder / "settings.json").read_text())
    harmless = ["data-dir", "results-dir", "shared-model", "test-period-open"]     # moved folder, lock opened later
    harmless += ["wait-seconds", "round-timeout"]        # they matter for the demo; other runs stop at a lost client
    if settings["method"] != "newcomer":
        harmless += ["weeks", "newcomer-epochs"]         # no other method reads these two
    if any(used.get(key) != value for key, value in settings.items() if key not in harmless):
        return "made with OTHER SETTINGS, delete to repeat"
    if used.get("started-from", "") != fingerprint(settings["shared-model"]):
        return "made from ANOTHER SHARED MODEL, delete to repeat"          # that run was repeated or deleted
    return "finished"


def reserve(folder):
    """Stop if another runner works on this experiment: two at once would write into the same files."""
    folder.mkdir(parents=True, exist_ok=True)
    lock = open(folder / "runner.lock", "w")
    try:
        fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"Another runner is working on {folder}, so this one stops. To see what is finished, add --list.")
    return lock                                          # free again when this process ends, also after a crash


def main():
    """Go through the runs of one file; a failed run does not stop the others."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("--smoke", dest="option", action="store_const", const="smoke", default="")
    parser.add_argument("--rehearsal", dest="option", action="store_const", const="rehearsal")
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)      # `kill` works like Ctrl-C: it also ends the training
    problems, changes, flower_failed = 0, set(), False
    runs = read_runs(options.file, options.option)
    if not options.list:
        lock = reserve(ROOT / "results" / options.option / Path(options.file).stem)     # noqa: F841, stays open
    for name, settings in runs.items():
        start, folder, now = time.time(), Path(settings["results-dir"]), state(settings)
        if now == "missing" and not options.list:
            now = "finished" if run(settings) else "FAILED, read log.txt in"
        if now != "finished":
            problems += 1
            # A demo runs in Docker, where the hint below does not help.
            flower_failed |= now.startswith("FAILED") and settings["method"] == "fedavg" and not settings["demo"]
            print(f"{name}: {now} {folder}", flush=True)
            continue
        summary = json.loads((folder / "results.json").read_text())
        facts = f"mean MAE {summary['means']['mae']:.4f} kW, " if summary["split"] != "test" else ""   # read test
        if "best" in summary:                                                                        # scores once
            facts += f"best round {summary['best']['round']} of {settings['num-server-rounds']}, "
        print(f"{name}: finished, {facts}{time.time() - start:.0f} s", flush=True)
        changes.update(changed_modules(folder))
    if flower_failed:
        print("A FedAvg run failed. If its log.txt shows no reason, stop Flower's background process with "
              "'pkill -f flower-superlink' and start the same command again.")
    if changes:
        print(f"Changed after these runs: {', '.join(sorted(changes))}. A finished run is not repeated for that: "
              "if the change matters for it, delete its folder and start again.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
