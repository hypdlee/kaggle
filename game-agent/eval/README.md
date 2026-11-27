# Offline evaluation on unseen-style games

## Why

Every Kaggle submission takes about 6 hours, and the public score mixes 4 sample games (played by the public
scripted solvers) with 12 unseen games. Changes to the unseen-game agent show up as a few thousandths. This notebook
scores agent variants on games none of our code was written for, before any of them costs a submission.

## What it uses

- **Games:** the public dataset **GGA Open Jam Games Test Set** by alex chilton: 54 open-source js13k jam games
  (MIT for 49 of them), each with a score reader, plus a scoring script that plays an agent file through the
  competition's own harness. 25 games are scored and non-trivial; the default set here is 12 of them, about 2 per
  genre (Racing, Shooter, Action, Platformer, Arcade, Puzzle, Adventure). `off_line` is left out because it is also a
  sample game.
- **Model:** Gemma 4 31B, loaded once in the notebook. The scoring script plays each game in its own process, so
  `agent_remote.py` sends Gemma calls to a small local server (`gemma_server.py`) instead of loading the 62 GB model
  per game. The server answers one request at a time, so each game sees the reply latency it would see in the
  competition.
- **Agent:** the exact v2 and v3 cells from the submission notebook (`run3/`), with settings passed per variant
  through the environment (`GGA_FLAGS`).

## Files

| File | What |
| --- | --- |
| `gga_offline_eval.ipynb` | the Kaggle notebook (setup, agent files, server, smoke check, variant loop, report) |
| `setup_cell.py` | preflight checks, copies harness and games to a writable folder, installs Chromium, loads Gemma |
| `agent_remote.py` | agent file for the scoring script: v2 + v3 cells, Gemma calls over HTTP, settings from `GGA_FLAGS` |
| `gemma_server.py` | the local Gemma server |
| `smoke_cell.py` | plays one game for 20 s and stops the notebook if the agent never reaches Gemma |
| `run_cell.py` | runs each variant on the game set, saves `eval_results.csv` after each variant |
| `report_cell.py` | per-game, per-genre and mean tables, and each variant against the first one |
| `tests/test_server_and_agent.py` | local test with a stand-in model: settings applied, calls served, fallback when the server is down |

## How to run on Kaggle

1. Create a new notebook and import `gga_offline_eval.ipynb` (File > Import Notebook).
2. Inputs: the competition data; Models > Gemma 4 > Other > `gemma-4-31b-it-qat-w4a16-ct` > V2;
   Datasets > "GGA Open Jam Games Test Set". Accelerator RTX Pro 6000, internet off.
3. Save & Run All. About 1 h per variant; the default 3 variants (`v2`, `v2_probe`, `v3_full`) take about 3.5 h.
   Results appear in the log and in the output files `eval_results.csv` and `eval_results.md`.

Edit `VARIANTS` in cell 5 to test other settings; `GAME_SET = 'all'` plays every scored non-trivial game.

## How to read it

Normalised as the host does, `(raw - idle) / (reference - idle)` clipped to [0, 1], but against the dataset's weak
reference (random or fixed input over 2 min of game time), not a human. Compare variants with each other. The report
prints each variant's mean difference from the first variant and on how many games it is better or worse by more
than 0.05. Each game is played once per variant, so treat single-game differences as noisy and look at the counts.

## Not tested yet

Checked locally only (stand-in model, stand-in scoring script that loads the real agent file in a subprocess). The
first Kaggle run is the real test; the smoke check in cell 4 is there to fail fast if the scoring script loads the
agent differently than expected.

## Runs

| Run | Kaggle notebook | Started | Status |
|---|---|---|---|
| eval1 (v1) | juniorak/gga-offline-eval, Version 1 | 27 Nov 2026 | Failed in 11 s: the GPU check looked for `nvidia-smi` only at /usr/bin, which the latest Kaggle image (Python 3.13) doesn't use. Fixed in setup_cell.py: search the PATH, fall back to torch. |
| eval1b (v2) | juniorak/gga-offline-eval, Version 2 | 27 Nov 2026 | Done in 84 min, clean (0 server errors, Gemma about 0.43 s per call). Results below. |
| eval2 | juniorak/gga-offline-eval, Version 3 | 27 Nov 2026 | Done in 3 h, clean (0 server errors). 19 games (all scored minus the 5 saturated). Results below. |

## eval1b results (12 jam games, 2 min each, one run per variant)

| Game | Genre | v2 | v2_probe | v3_full |
|---|---|---|---|---|
| roads | Racing | 1.00 | 1.00 | 1.00 |
| lazer_car | Racing | 0.62 | 0.62 | 0.82 |
| radius_raid | Shooter | 1.00 | 1.00 | 1.00 |
| junojs | Shooter | 0.42 | 0.44 | 0.35 |
| pulse | Action | 1.00 | 1.00 | 1.00 |
| far_from_ground_control | Action | 0.92 | 1.00 | 0.96 |
| falling_down | Platformer | 0.00 | 0.00 | 0.00 |
| boing_kat | Platformer | 0.94 | 0.94 | 0.61 |
| stay_off_the_line | Arcade | 1.00 | 1.00 | 1.00 |
| hyperspace | Arcade | 0.11 | 0.11 | 0.00 |
| terraform | Puzzle | 0.27 | 0.12 | 0.16 |
| cat_out | Adventure | 1.00 | 1.00 | 1.00 |
| **Mean** | | **0.689** | **0.686** | **0.659** |

What it says:

- **v3_full is worse** (-0.030; worse on 4 games, better on 1). This agrees with the leaderboard (v3 full about -0.007 public). The score reader and controller arms stay off.
- **The probe alone is neutral** (-0.003, one game up, one down). Run 6 (probe only) should land near run 2/run 5 (0.320/0.321).
- **The set is too easy for this agent:** 6 of 12 games sit at 1.00 in every variant, because the reference is a weak random/fixed-input player. Only 6 games (lazer_car, junojs, far_from_ground_control, boing_kat, hyperspace, terraform) separate the variants, and falling_down is 0 everywhere.
- **Noise is not measured yet:** one run per variant. Differences under about 0.03 on the mean, or one game flipping, should not be trusted.

Next eval: drop the 6 saturated games, add harder ones from the 25 scored games, and play v2 twice to measure run-to-run noise.

## eval2 results (19 hard games, 2 min each)

| Game | Genre | v2 | v2_rep | v2_img512 | v2_noquiet |
|---|---|---|---|---|---|
| far_from_ground_control | Action | 0.36 | 1.00 | 1.00 | 1.00 |
| gauntlet_13c | Action | 1.00 | 1.00 | 1.00 | 1.00 |
| bridge_the_gap | Arcade | 0.33 | 0.33 | **1.00** | 0.33 |
| dive_and_pick | Arcade | 1.00 | 1.00 | 1.00 | 1.00 |
| hyperspace | Arcade | 0.11 | 0.11 | 0.11 | 0.11 |
| backspace_figadore | Platformer | 1.00 | 1.00 | 1.00 | 1.00 |
| boing_kat | Platformer | 0.94 | 0.94 | 0.94 | 0.94 |
| falling_down | Platformer | 0.00 | 0.00 | 0.00 | 0.00 |
| glitched_15 | Puzzle | 0.25 | 0.25 | **0.75** | 0.25 |
| terraform | Puzzle | 0.29 | 0.13 | **0.59** | 0.08 |
| lazer_car | Racing | 0.62 | 0.62 | 0.62 | 0.62 |
| lovely_drive | Racing | 0.45 | 0.45 | **0.75** | 0.45 |
| rainbow_dash | Racing | 1.00 | 1.00 | 1.00 | 1.00 |
| junojs | Shooter | 0.30 | 0.42 | 0.37 | 0.42 |
| reverse_ground_battle | Shooter | 0.68 | 0.68 | 0.58 | 0.68 |
| sopwith_back | Shooter | 0.43 | 0.43 | 0.36 | 0.43 |
| starship_toggle | Shooter | 0.43 | 0.43 | 0.43 | 0.43 |
| super_section | Shooter | 0.96 | 0.96 | 0.96 | 0.96 |
| captain_katamov | Strategy | 0.34 | 0.97 | 0.34 | 0.97 |
| **Mean** | | **0.552** | **0.617** | **0.673** | **0.614** |

Mean Gemma time was 0.40 s in all four variants.

What it says:

- **Run-to-run noise is large offline.** Two identical v2 runs differ by 0.064 on the mean. Almost all of that comes
  from two all-or-nothing games: far_from_ground_control (0.36 vs 1.00) and captain_katamov (0.34 vs 0.97). A gap
  in the mean of under about 0.07 from one run each means nothing.
- **512 px frames look like a real gain, not noise.** Compare against the three 768 px runs (v2, v2_rep, v2_noquiet,
  mean 0.594): img512 is +0.08. It wins on four games where all three 768 px runs agree exactly, so those games are
  stable: bridge_the_gap 0.33 to 1.00, glitched_15 0.25 to 0.75, lovely_drive 0.45 to 0.75, terraform 0.17 avg
  to 0.59. It loses a little on two shooters (reverse_ground_battle -0.10, sopwith_back -0.07). It is not faster
  (0.40 s per reply either way), so the change is in what Gemma does with the frame, not in reaction time.
- **The quiet hint makes no difference.** v2_noquiet matches v2_rep on 17 of 19 games. Run 8 is dropped.
- **Two games end in `action_error`** (glitched_15 in three runs, falling_down once), and falling_down is 0
  everywhere. Worth a look later.
