# AI-usage log

[Return to project](../README.md)

Every session with an AI assistant gets a line here, on the day it happens. The module asks to document all AI chats and to cite them. The last column is filled in by the author of this project, only after reading and running that part.

| Date | Tool | Used for | Result in this repository | Read, run and changed by the author |
|---|---|---|---|---|
| 26–27 Dec 2026 | Claude Code [1] | Planning: compare the contract plan with the repository, validate the data audit, make a day-by-day plan, and trial runs with a simpler model and the naive forecasts, also scored on the test period (line 9 of the [deviations](deviations.md)) | None | — |
| 29 Dec 2026 | Claude Code [1] | First version of all code (the starter), with tests and a trial on training and validation days | `netload/`, `experiments/`, `scripts/`, `tests/`, `web/`, the Docker files, `pyproject.toml`, `data/*.csv`, `docs/starter.md`, `LICENSE`, six lines in `.gitignore` | Not yet |
| 30 Dec 2026 | Claude Code [1] | First practical phase: install the starter on the branch `starter`, run the data pipeline and its tests on the real data, plant mistakes to test the tests, first chosen by hand and then all simple ones with a program, write the protocol and the list of deviations, run the model study. Then two checks of everything by separate agents of the same assistant, and the corrections after them | `docs/protocol.md`, `docs/deviations.md`, `docs/versions.txt`, this log, `evidence/`, notebooks 03 and 04, `experiments/model_rates_local.yaml`, changes in `README.md`, `docs/data-quality.md`, `docs/starter.md`, `experiments/`, `scripts/tables.py`, `tests/`, `netload/runner.py` (it refuses unknown words in experiment files), and comments and docstrings in the other modules of `netload/` | Not yet |

Sessions before 26 December, if there were any, are not listed yet.

## References

[1] Anthropic, “Claude Code,” AI coding assistant, chat session, Dec. 26–30, 2026. The chat is private; an export is handed in as an attachment.
