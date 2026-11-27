# Offline eval for the Qwen3.8-Flash-Next agent

Kaggle notebook: **juniorak/gga-qwen-eval** (a copy of our fork of "GGA Agent 0.339+", so it carries all the Qwen
inputs), plus Datasets > "GGA Open Jam Games Test Set" (alexchilton).

`gga_qwen_eval.ipynb` = cells 1 to 30 of `ozertuu_gga_0339_v8.ipynb` (the public notebook, unchanged: SGLang server,
backend, agent, scripted solvers, routing), then:

| Cell | File | What it does |
|---|---|---|
| E1 | `e1_setup.py` | copies the jam games and harness to /tmp, waits for Chromium and for the model server |
| E2 | (writefile) | copies of cells 9, 12, 18, 30 and `agent_qwen_remote.py` into /tmp/gga_qwen |
| E3 | `e3_smoke.py` | one 20 s game; stops if the agent never reaches the model |
| E4 | `e4_run.py` | variants x every non-trivial scored game, 2 min each |
| E5 | `e5_report.py` | per-game tables (norm, and norm3 capped at 3x the reference), means, seed spread |

`agent_qwen_remote.py` runs in each game's process: it rebuilds the agent from those cells with the server-launch
helpers stubbed out (the server already runs in the notebook), applies `GGA_FLAGS`, logs every model call with its
time, and with `GGA_JITTER_SEED` starts each game with a seeded random 0 to 1 s wait.

**Why seeds:** the model decodes greedily, so an exact rerun replays itself almost move for move and hides the noise
(see run9/README.md). A random start delay makes repeats diverge the way a real change does, so the spread across
seeds is the real noise floor. A change counts only if it beats that spread.

## Runs

| Run | Version | Started | Status |
|---|---|---|---|
| eval3 | 1 | 27 Nov 2026 21:10 | running: the public agent unchanged, 3 seeds, 24 games. Model ready at 404 s; smoke passed (roads 864 in 20 s, 21 calls, 0.73 s per call). |
