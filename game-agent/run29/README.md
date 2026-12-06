# run29: speed measurement (no submission yet)

Kaggle Version 7 ("run29 speed test (FULL_COMMIT, think 4000)") of juniorak/gga-0-388-stateful-thinking-coach-fast-actor, saved Sun 6 Dec 2026 about 11:10 Malta time.

It is run27's code (128k coach context, thinking 4000) with two edits:

1. `FULL_COMMIT = True` in the config cell, so the model server also starts in the save run. In the competition rerun the server starts anyway, so this changes nothing there.
2. A new cell before "6. Submit" (`speed_test_cell.py`). It runs only when `FULL_COMMIT and not RERUN`, so never during scoring. It sends coach-sized requests to the server and prints `BENCH` lines: completion tokens, seconds and tokens per second for two short-prompt coach calls, one ~20k-token prompt, and one coach call while actor-style calls run alongside (MAXREQ=2). It then prints the server's `accept len` / `gen throughput` log lines, which show how well the draft model's guesses are accepted.

Purpose: learn the coach's real speed and the draft model's acceptance before changing `SPEC_STEPS` (now 3). The coach drops replies older than 75 s, and real-time games keep running while it thinks.

Result: pending.
