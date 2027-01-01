# The starter: a first version of all the code

It forecasts the 96 quarter-hour values of tomorrow for one household from its last 7 days and the calendar, without
collecting the data of the households in one place. Data: Fluvius Open Data, quarter-hour values of 2024 for 2,400
anonymous meters.

An AI assistant wrote this code on 29 December 2026, and tested and changed it until 1 January 2027, see the [AI-usage log](ai-usage.md).

## Merge this branch

Keep the repository in the Linux file system, on Linux or in WSL 2 (not under `/mnt/c`). Work on the branch `starter` until
your coach has accepted it. Then, while no run is going on (`git switch main` takes the new files away for a moment):

    git switch main
    git merge starter
    git push
    git push --tags                                        # a normal push leaves the tags behind

## What is where

| File | What it does | Know it |
|---|---|---|
| `netload/config.py` | the fixed numbers of the data: split dates, household types, the draw, paths | line by line |
| `netload/ingest.py`, `clock.py`, `households.py`, `export.py` | raw zip -> household lists and one `.npz` file per household (PC only) | main idea |
| `netload/store.py`, `windows.py`, `evaluate.py` | the loader, the windows and calendar columns, the metrics and naive forecasts | line by line |
| `netload/models.py`, `training.py` | four candidate models and THE training function that every variant uses | line by line |
| `netload/client_app.py`, `server_app.py`, `strategy.py` | the Flower app: FedAvg with a fixed client order and clear rules for failures | line by line |
| `netload/variants.py`, `gossip.py` | without Flower: local-only, centralised, fine-tuning, new households; gossip, hybrid | line by line |
| `netload/runner.py`, `experiments/*.yaml`, `results.py` | one run after the other; what every run leaves in `results/` | main idea |
| `netload/compare.py`, `scripts/tables.py`, `figures.py` | the statistics; every table and figure of the report | each number |
| `netload/recorder.py`, `leak_check.py` | containers and Raspberry Pis: a copy of every reply, and the data-locality test | line by line, except the memory part |
| `compose.yaml`, `Dockerfile`, `Dockerfile.web`, `web/` | the demo: server, 5 clients, API and dashboard | main idea |
| `tests/` | one file per part | what each test proves; not how `fake_grid.py` and `test_demo.py` work |
| `notebooks/03_one_sample_by_hand.ipynb`, `04_which_model.ipynb` | one sample rebuilt from the raw file; the choice of the model | line by line |
| `notebooks/05_one_round_by_hand.ipynb`, `06_does_learning_together_help.ipynb` | three rounds of FedAvg and one of gossip in plain sums; the rehearsal of all experiments | line by line |
| `docs/protocol.md`, `docs/deviations.md`, `evidence/` | the rules; the differences from the contract; the logs behind the results | every line |

"Line by line" is what the jury can ask about. All defaults are in `[tool.flwr.app.config]` in `pyproject.toml`; an
experiment file only names what differs.

## Commands, in this order

    # uv is a fast installer: https://docs.astral.sh/uv
    uv venv --python 3.12 --clear         # replaces .venv, the environment of your notebooks
    uv pip install -e ".[pc]" -r requirements.txt    # starter and notebooks; brings PyTorch's GPU build, 7 GB
    source .venv/bin/activate             # again in every new terminal
    pytest                                # tests on real data are skipped while the files are missing
    uv pip freeze --exclude-editable > docs/versions.txt    # commit it: the exact versions behind your results

    mkdir -p data/raw
    cp notebooks/raw.zip data/raw/        # the file your notebooks use; else download it from the release dataset-v1.0
    python -m netload.ingest              # reads all 2,400 meters: about 1 minute, 430 MB memory
    python -m netload.households          # draws the 216 households: must leave data/households.csv unchanged
    python -m netload.export              # writes data/processed/households/<meter>.npz
    pytest                                # now with the real data
    python scripts/naive_ranking.py       # the naive forecasts on training and validation days, per role of the households

Then the experiments, in this order (times on 4 CPU cores):

    python -m netload.runner experiments/proofs.yaml             # same seed, same losses; Flower = plain PyTorch; 1 minute
    python -m netload.runner experiments/exp1.yaml --smoke       # all variants, 8 households, 3 rounds; 2 minutes
    python -m netload.runner experiments/model_rates.yaml        # the best learning rate of each candidate; 5 minutes
    python -m netload.runner experiments/model_rates_local.yaml  # the same for local-only training; 9 minutes
    python -m netload.runner experiments/model_study.yaml        # choose the model; 13 minutes
    python -m netload.runner experiments/dry_run.yaml            # choose the learning rates; 3 hours
    python -m netload.runner experiments/dry_run_gossip.yaml     # the same for gossip and hybrid; 4 hours
    python -m netload.runner experiments/exp1.yaml --rehearsal   # Experiment 1 without the test period; 4.5 hours
    python scripts/tables.py results/rehearsal/exp1              # tables and criteria; then scripts/figures.py
    python -m netload.runner experiments/recipe.yaml --rehearsal # recipe for new households, from these models; minutes
    python scripts/tables.py results/rehearsal/recipe            # its table "recipe"; the rule is in recipe.yaml
    # fix all settings, also the recipe in exp3.yaml, and commit them; then: git tag config-v1
    # only after the tag: set test-period-open = true in pyproject.toml, and commit only this line
    python -m netload.runner experiments/exp1.yaml               # refused until the test period is open; 4.5 hours
    python -m netload.runner experiments/exp3.yaml               # new households; needs Experiment 1; minutes
    python -m netload.runner experiments/exp2.yaml               # local epochs and participation; 6 hours
    python -m netload.runner experiments/round_time.yaml         # seconds per round of FedAvg, gossip, hybrid; 2 minutes

`exp3.yaml` and `exp2.yaml` also work with `--rehearsal`: Experiment 3 then starts from the models of the rehearsal of
Experiment 1, and the test period stays closed.

## Rules for runs

- **Always use the runner.** A bare `flwr run` simulates 2 households, not 160, and has no data or results folder. To see
  what is finished, add `--list` to the command. Without it, a second runner on the same file stops at once: it would
  delete the run that is going on.
- **Start a long run in a terminal window of its own and leave that window open.** Closing it can stop the run, and WSL 2
  can stop everything when its last window is closed. The PC must not go to sleep.
- **A run is finished only when its folder contains `DONE`**: `flwr run` ends with exit code 0 even after an error. After
  a crash, start the same command again: finished runs are skipped. A finished run that was made with other settings, or
  from a shared model that has changed since, is reported. If a run says FAILED, read its `log.txt`. If this log has
  `raylet` and `timed out during startup`, the PC was too busy: Flower starts its client processes with the program Ray.
  Close other programs and start the same command again.
- **After a change in the code the runner does not repeat finished runs.** It only names the modules that have changed
  since. If the change matters for a run, delete the folder of that run and start the runner again.
- **Do not change `netload/` or `experiments/` while a run is going on.** The long runs start when you stop working, so one
  copy of the repository is normally enough. To go on programming during a run, start it in a second copy: commit,
  `git clone . ../runs`, copy `data/processed` into it, and start the runner there, with the same environment. Before every
  later start: commit here and run `git -C ../runs pull --tags origin HEAD`, otherwise it runs with old settings. Copy its
  results back with `cp -r ../runs/results/. results/`, because the tables, the dashboard and the demo look here.
- **Memory.** Flower uses one client process per processor, up to 0.7 GB each; the runner takes fewer if there is not
  enough memory. WSL 2 gets only half of the memory of the PC. If `free -g` shows a total below 5 there, write the lines
  `[wsl2]` and `memory=6GB` into the file `C:\Users\<you>\.wslconfig`, run `wsl --shutdown` in PowerShell and open Ubuntu
  again. It then shows 5: Linux keeps a part for itself, and `free -g` cuts off the decimals.
- **Ctrl-C stops the runner, but not the FedAvg run inside Flower.** Stop that one too:

      flwr list                           # shows the number of the run
      flwr stop <run id>
      pkill -f flwr-simulation            # Linux and WSL: "flwr stop" alone leaves the training process working

- **Flower does not work on your PC yet?** Write `fedavg: {method: fedavg-plain}` in `experiments/exp1.yaml`: the same
  training without Flower, with all clients in every round; in the tests both gave the same losses. So the other steps can
  go on. Criterion 2 and Experiment 2 need Flower: set the line back later and repeat the runs that the runner names.
- **Flower leaves one background process running, `flower-superlink`.** It serves every later FedAvg run on this PC with
  the environment that started it, also runs of another folder. So stop it after the Flower quickstart and after every
  change of a package version, while no run is going on: `pkill -f flower-superlink`. The next run starts a new one.
- **All WSL distributions share one network, so only one of them may have a running server.** For the clean install in a
  second distribution, first stop the server in the old one (same command). Otherwise it takes over the FedAvg runs of the
  new one, which then say FAILED although their log looks normal, and it overwrites the old results if the folder has the
  same path. Check in the new one, before its first FedAvg run: `curl http://127.0.0.1:39091/health` must fail. Did it
  happen anyway? Stop the old server and start the same command again: only the failed runs are repeated.

Every run stores its scores for one split. In the final runs of Experiments 1 and 2 (`test-metrics: true`) all validation
days choose the round or epoch, and 15 November - 31 December gives the score. In all other runs 1 - 22 October chooses
and 23 October - 14 November gives the score, so no score comes from the days that chose its round or epoch. The runs
for new households (`recipe.yaml` and `exp3.yaml`) choose nothing: every household trains a fixed number of epochs on its
last weeks. The final Experiment 3 has the same test days as Experiments 1 and 2. While the test period is closed these
runs are scored on all validation days, 1 October - 14 November, and the own weeks end on 30 September.

**Choosing a learning rate** (`model_rates.yaml`, `model_rates_local.yaml`, `dry_run.yaml`, `dry_run_gossip.yaml`): compare
the column `mae` in the first table of `scripts/tables.py`. Below 0.1% difference it is a tie, and the rate that is used
now stays. If another one is clearly better, take it; in the two dry runs take the largest rate that is within 0.1% of the
best. The recipe for new households (`recipe.yaml`) has its own rule, with the table `recipe`: below 0.1% difference the
recipe in `exp3.yaml` stays. Otherwise take the first row, the recipe with the lowest mean error.

## Demo: 5 containers, API, dashboard and Raspberry Pis

    docker compose up --build             # first the steps above, up to netload.export; stop with Ctrl-C
    docker compose down                   # remove the containers

This starts the server, 5 clients, the run in `experiments/demo.yaml` (3 rounds), the API (http://localhost:8080/docs)
and the dashboard (http://localhost:8501). The clients run the same code and files as the simulation; Flower sends them
the code. Container 1 to 5 are the demo households of `data/households.csv`; each sees only its own file, read-only, and
writes only in its own folder `out/<household>/`: `messages/` (a copy of every reply), `log.csv` (seconds and memory per
message) and `forecast.npz`. The second view of the dashboard shows this file, but only of household 41, the first
container. For another household, start the dashboard without Docker (see below) and write `OWN_FOLDER=out/1774` before
its command; the folder of a Raspberry Pi must be copied to the PC first. Start a run again with
`docker compose run --rm run`. On a very busy PC a client can need more than the 80 seconds of `round-timeout` for an
answer. Then it counts as lost, and a round without any answer stops the run: close other programs and start it again.

The model of a demo is not trained before, so after 3 rounds its forecast is still almost the smoothed median. After
Experiment 1, remove the `#` before `shared-model` in `experiments/demo.yaml`: the demo then starts from that model.

API and dashboard also work without Docker, in an environment of their own (`uv venv web/.venv`, then
`uv pip install --python web/.venv/bin/python -r web/requirements.txt`), each in its own terminal:

    web/.venv/bin/uvicorn --app-dir web api:app --port 8080
    web/.venv/bin/streamlit run web/dashboard.py

The data-locality test:

    python -m netload.leak_check          # newest run: only weights and summary numbers, no readings?
    pytest -m docker                      # the demo tests, with a client that leaks on purpose (about 3 minutes)

The check looks for 8 or more copied readings in a row, at any scale or sign, and for a single reading that is sent
unchanged in place of a number. It skips 8 readings with fewer than 4 different values, because such a flat piece proves
nothing. So it does not find readings of hours in which the load hardly changes: household 695 has 52 of them in a row.
It also does not find a single reading that was scaled, nor reordered or otherwise changed readings. The files in `out/`
and `results/demo/` belong to the containers: delete them with `sudo rm -r`.

**Raspberry Pi** (64-bit system, Python 3.11 or newer). It needs no Docker and no copy of this project, only its own file.
The PC must be reachable on **TCP port 8000**. Household 1774 is `pi-1` and 1937 is `pi-2`. In this example the PC has the
address 192.168.1.20 and the Pi 192.168.1.31:

    ssh pi@192.168.1.31 mkdir -p netload                                   # on the PC
    scp data/processed/households/1774.npz pi@192.168.1.31:netload/        # on the PC
    cd netload && python3 -m venv venv && source venv/bin/activate         # on the Pi, like all that follows
    pip install flwr==1.47.0 torch==2.9.1                                  # torch 2.10.0 does not start on a Pi 4
    export FLWR_TELEMETRY_ENABLED=0 FLWR_DISABLE_UPDATE_CHECK=1
    python -c "import socket; socket.create_connection(('192.168.1.20', 8000), 5); print('reachable')"
    while true; do flower-supernode --insecure --superlink 192.168.1.20:8000 \
        --node-config "data-file='$PWD/1774.npz' local-folder='$PWD/out/1774'"; sleep 5; done       # stop: Ctrl-C twice

Then on the PC `docker compose run --rm run experiments/demo_pi.yaml` (5 rounds, waits for 7 clients), and afterwards
`scp -rp pi@192.168.1.31:netload/out/1774 out/`, so that the leak check also reads the messages of the Pi.

- A client that stops costs at most one slow round (`round-timeout`: 80 s for training, 80 s for scoring); started
  again, it joins the next round. `rounds.csv` shows how many clients trained and scored.
- When the server restarts, the run is lost: the clients come back by themselves, then start the run again.
- Port 8000 has no password: whoever reaches it can start code on all clients. Open it only for the demo.
- **Not tested: Windows and WSL 2.** Expected: set your home network to "private" in Windows and open the port, in
  PowerShell as administrator. Docker inside WSL 2 without Docker Desktop also needs mirrored networking.

      New-NetFirewallRule -DisplayName "Flower" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
      Remove-NetFirewallRule -DisplayName "Flower"        # after the demo

## Where every model starts

All models learn a correction on top of one simple forecast, the **smoothed median**: per quarter-hour the median of 21
values, namely the 7 days, each with the quarter-hour before and the one after. The correction is 0 before training, so
round 0 is the smoothed median itself. On the 37 validation days its mean error is already 1.7% lower than that of the
7-day median, the best of the four naive forecasts of the protocol (160 federation households). So the tables answer two
questions: is a model better than the best naive forecast, and how much of that comes from learning (columns "against
start")?

## Rules that the code enforces

- **The test period (15 November to 31 December) is closed.** `windows.py` refuses test days, and a run with
  `test-metrics: true` refuses to start, until `test-period-open = true` in `pyproject.toml`. An experiment file cannot
  open it. Change that line once, after the tag `config-v1`, and commit it.
- An experiment file with an unknown setting or an unknown word, such as `method: centralized`, does not start.
- An experiment stops at the first client that fails and leaves no `DONE`. Only a demo run goes on without it.
- Same seed: same first weights, same households in every round, same order of the training days, same order of averaging.
  On the same computer this gives the same losses. Another type of processor can round differently: with the instructions
  of an older processor the mean error of a FedAvg run changed by less than 0.001%.
- The scale of a window comes from its 7 input days only; the MASE divisor from the 259 training days only.
- Only weights and summary numbers (loss, metrics, number of days, household number) leave a client.

## Five numbers to name with care in the report

- Do not compare the **minutes and the seconds per round** of Experiment 1: FedAvg runs through Flower on all processors,
  gossip and hybrid on one. `experiments/round_time.yaml` measures all three in the same way.
- Megabytes are **calculated** from the size of the model and the number of transfers, not measured on the network.
- Megabytes **until convergence** can favour a method that converges early to a worse model. So the table `cost` also has
  the megabytes until all runs of that experiment have reached the same loss. Every experiment has its own loss: compare
  these megabytes only inside one table.
- The memory of a client is an **upper bound**: it adds three processes, and memory they share is counted more than once.
- Seconds per forecast are for one day alone on the PC. For FedAvg in Experiment 1 they look higher, because several
  clients compute at the same time: compare them only in `round_time.yaml`. A Raspberry Pi is slower.

## Tested from 29 December to 1 January, and not tested

Tested on Linux with 4 CPU cores and the real `raw.zip`, with versions 1.47.0 of Flower and 2.9.1 of PyTorch:

- From an empty environment to the 216 household files: reading the raw file took 58 seconds; the two lists in `data/`
  came out unchanged. Experiment 1 in small (`--smoke`, 21 runs) took 95 seconds.
- 146 tests (repeated on 1 January): 4 of them need Docker, 1 needs `raw.zip`. Mistakes that were planted on purpose
  make them fail (`evidence/sc1_planted_mistakes.md`).
- All experiments as a rehearsal on 31 December and 1 January, on training and validation days only: Experiments 1 and 3
  and the recipe with 160, 40 and 16 households and 3 seeds (111 runs), and Experiment 2 with one seed (5 runs).
- The proofs with 8 households: the same seed gives the same losses twice, and FedAvg in plain PyTorch gives the losses of
  Flower, also over 600 rounds with 160 households (`evidence/proofs.txt`). With a broken household file the run stops
  without `DONE`.
- A training process that was killed: the run is reported as FAILED within a minute and leaves no `DONE`.
- `results/`, `.venv` or the whole project folder deleted while Flower's background process was running: later runs work.
- The demo: rounds of 13 to 16 seconds; a stopped container cost one round of 94 seconds; a client outside Docker joined
  and used 625 MB of memory; a client that leaks on purpose was found.
- The client app with PyTorch 2.9.1 on an emulated Raspberry Pi 4, without the network connection.

Not tested: Windows, WSL 2, Docker Desktop, a real Raspberry Pi, a GPU, Python 3.13, and the Docker image with PyTorch's
own CPU build (that site was blocked; the test used the same version from another source).

## Open decisions

1. Optimizer and learning rates. The dry run, on validation days, changed the rates of FedAvg, gossip, hybrid and
   fine-tuning (`evidence/dry_run.txt`, `evidence/dry_run_gossip.txt`). The model study of 30 December kept the MLP
   (`evidence/model_study.txt`). Approve both, or change them before the tag `config-v1`.
2. 600 rounds, and a `patience` of 10 epochs for early stopping. In the rehearsal the best round was 351 to 599.
3. Start from the smoothed median, or from the 7-day median of the contract? If no training helps a household, the start
   stays its forecast.
4. The optimizer starts fresh in every round and epoch, in all variants, so that they stay comparable.
5. Gossip: random pairs, both nodes take the average. Megabytes: 2 models per pair, 2 models per client for a FedAvg
   round, and hybrid pays for both. One MLP has 0.34 MB. Sending models only for scoring is listed separately
   (`evaluation-megabytes`).
6. The licence (`LICENSE`, Apache 2.0) came with the Flower quickstart; check that it is the one you want.
