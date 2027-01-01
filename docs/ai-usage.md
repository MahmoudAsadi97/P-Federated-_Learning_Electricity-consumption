# AI-usage log

[Return to project](../README.md)

Every session with an AI assistant gets a line here, on the day it happens. The module asks to document all AI chats and to cite them. The last column is filled in by the author of this project, only after reading and running that part.

| Date | Tool | Used for | Result in this repository | Read, run and changed by the author |
|---|---|---|---|---|
| 26–27 Dec 2026 | Claude Code [1] | Planning: compare the contract plan with the repository, validate the data audit, make a day-by-day plan, and trial runs with a simpler model and the naive forecasts, also scored on the test period (line 9 of the [deviations](deviations.md)) | None | — |
| 29 Dec 2026 | Claude Code [1] | First version of all code (the starter), with tests and a trial on training and validation days | `netload/`, `experiments/`, `scripts/`, `tests/`, `web/`, the Docker files, `pyproject.toml`, `data/*.csv`, `docs/starter.md`, `LICENSE`, six lines in `.gitignore` | Not yet |
| 30 Dec 2026 | Claude Code [1] | First practical phase: install the starter on the branch `starter`, run the data pipeline and its tests on the real data, plant mistakes to test the tests (first chosen ones, then all simple ones with a program), write the protocol and the list of deviations, run the model study. Then two checks of everything by separate agents of the same assistant, and the corrections after them | `docs/protocol.md`, `docs/deviations.md`, `docs/versions.txt`, this log, `evidence/`, notebooks 03 and 04, `experiments/model_rates_local.yaml`, changes in `README.md`, `docs/data-quality.md`, `docs/starter.md`, `experiments/`, `scripts/tables.py`, `tests/`, `netload/runner.py` (it refuses unknown words in experiment files), and comments and docstrings in the other modules of `netload/` | Not yet |
| 31 Dec 2026 and 1 Jan 2027 | Claude Code [1] | Second practical phase: check the federated code, compare learning rates and numbers of rounds for FedAvg, gossip, hybrid and fine-tuning, change these settings, rehearse Experiments 1, 2 and 3 on validation days, choose the recipe for new households, write the status page for feedback moment 1. Then a check of everything by separate agents of the same assistant, and the corrections after it | New settings in `pyproject.toml` and `experiments/`, new files in `evidence/`, `docs/status-feedback-1.md`, notebooks 05 and 06, a second measure of traffic in `scripts/tables.py` and `scripts/figures.py`, a lock against two runners at once in `netload/runner.py`, checks for damaged or unequal results in `netload/compare.py`, a clear message for a damaged household file in `netload/store.py`, tests for all of this, and the results of these runs in `docs/protocol.md`, `docs/deviations.md`, `docs/starter.md` and `README.md` | Not yet |
| 1 Jan 2027 | Claude Code [1] | Third practical phase: a new dashboard with three views, the two manuals, the installation manual followed on a fresh Ubuntu, the demo rehearsed with two emulated Raspberry Pis, and accidents caused on purpose. Then a check by separate agents of the same assistant, and the corrections after it | `web/`, `docs/installation.md`, `docs/user-manual.md`, `docs/images/`, `scripts/pi_client.sh`, `scripts/check_pis.py`, `evidence/rehearsal_demo.txt`, another rule for the best round of a demo in `netload/server_app.py`, tests, and changes in `README.md`, `docs/starter.md`, `docs/protocol.md` and `docs/status-feedback-1.md` | Not yet |

Sessions before 26 December, if there were any, are not listed yet.

## References

[1] Anthropic, “Claude Code,” AI coding assistant, chat session, Dec. 26, 2026 – Jan. 1, 2027. The chat is private; an export is handed in as an attachment.
