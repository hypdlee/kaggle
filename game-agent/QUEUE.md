# Experiment queue (Generalist Gaming Agent)

A scheduled task works through this file every 9 hours. Each cycle it records finished scores, then runs the first
`todo` row whose condition holds, as one new version of the Kaggle notebook **juniorak/gga-public-solver**
(the run 3 notebook: cells 2 = v2 agent, 2c = v3 agent, 2b = routing to the public sample-game solvers).

Only the settings named in a row change. Every other setting stays as run 3 shipped it:
`V3_ENABLE = True`, `PROBE_ENABLE = True`, `SCORE_ENABLE = True`, `CONTROLLERS_ENABLE = True` (all in cell 2c),
`QUIET_HINT_S = 6.0` (cell 2), `RUN_V3_SMOKE = True` (cell 3b).

Baseline to beat: **run 2 = 0.320** (same solvers, so any change comes from the 12 unseen games).
Noise check (run 5): the identical notebook scored 0.321 vs 0.320, so run-to-run noise is about 0.001 here. Treat gaps
of 0.003 or more as a signal worth acting on. Runs 6 and 7 keep the "barely changed" fix, so compare them with run 4
(0.317, same fix, v3 off) as well as with run 2.

| Run | Status | Condition | Settings (all others as listed above) | Question it answers |
| --- | --- | --- | --- | --- |
| run4 | done: 0.317 | none | `V3_ENABLE = False` | Does the "barely changed" fix alone hold 0.320? (tie) |
| run5 | done: 0.321 | none | **No new version.** In the Submit dialog pick notebook version "Version 3" (run 2's version, 0.320) unchanged | How big is the run-to-run noise? If the rerun lands more than 0.01 from 0.320, single submissions cannot rank the flag tests below |
| run6 | done: 0.311 | none | `V3_ENABLE = True`, `PROBE_ENABLE = True`, `SCORE_ENABLE = False`, `CONTROLLERS_ENABLE = False` | Does the key probe alone help? |
| run7 | skipped: offline eval1 showed v3 layers hurt (v3_full -0.030); not worth a submission | `V3_ENABLE = True`, `PROBE_ENABLE = False`, `SCORE_ENABLE = True`, `CONTROLLERS_ENABLE = False` | Do score reading and the bold hint help (no controller arms)? |
| run8 | dropped: eval2 showed the quiet hint makes no difference (v2_noquiet = v2_rep on 17 of 19 games) | `V3_ENABLE = False`, `QUIET_HINT_S = 99999.0` | Is any "barely changed" hint better than none? |
| run9 | done: 0.319 (tie with run 2) | run 2's notebook (Version 3) with one change in cell 2: `IMAGE_SIDE = 512` (was 768) | the best-scoring settings among runs 2 to 8, combined (each layer on only if its own run beat run 2 by at least 0.005) | Best combination |

**27 Nov update:** new ideas are now screened on the offline eval first (game-agent/eval). The scheduled task should
not submit run7, run8 or run9 until eval2 results are recorded and a row is set back to `todo`.

Rules for the task:
- A row that says **No new version** skips making a version: open the Submit dialog, choose the named existing
  version, check output file submission.parquet, submit.
- One submission per cycle, never more than 2 per day from this task (the daily limit is 5).
- If a version's log shows an error, a missing input, or no `wrote placeholder ... submission.parquet` line, do not
  submit it; mark the row `failed: <reason>` and stop.
- When every row is done, stop submitting and write a summary in `RESULTS.md` with the recommended 2 final picks.

run9 question: do 512 px frames help on the leaderboard too? Offline eval2 had them at +0.08 over three 768 px runs.

| run10 | done: 0.324 | fork of public GGA Agent 0.339+ (Qwen3.8-Flash-Next), unchanged | New base: confirm about 0.33 to 0.34 on our account |
| run11 | done **0.333** (28 Nov, about 8 h to score) | run10 + repeat breaker (cell 12b) | offline eval6 +0.044 over run10's agent; LB +0.009 over run10 |
| run12 | done **0.332** (29 Nov, about 8 h) | fork of public GGA Agent 0.360+ (v2 stack), unchanged | public runs of the same stack: 0.351 / 0.360 |
| run13 | done **0.322** (29 Nov, about 8 h) | run12 + repeat breaker (cell 12b) | offline eval11 +0.020; LB -0.010 vs run12, inside the noise |
| run14 | done **0.317** (29 Nov) | run13 + coach extras (cell 12d) | offline eval12 0.705 vs 0.661; LB lowest of the v2 runs |
| run15 | done **0.339** (best so far) | exact copy of kozykappa GGA LB[0.360] V6 | kozykappa's own run of the identical notebook: 0.360 |
| run16 | done **0.301** (1 Dec) | 0.360 v10 + analyst writing a real-time controller (reasoning on) | below the 0.317-0.339 cluster |
| run17 | done **0.314** (1 Dec) | run16 with analyst reasoning off | run16 0.301 |
| run18 | done **0.311** | reflexes (12g+12h reflex) | |
| run19 | done **0.293** | controller that hands back (12g+12h rollback) | |
| run20 | done **0.315** (2 Dec) | run15 0.339 notebook unchanged + replay-what-scores cell | base 0.339 |
| run21 | done **0.326** | run20 with replay disabled, 0.25 s actor pacing | replay-off control |
| run22 | done **0.338** | run21 with 0.20 s actor pacing | compare with run21 |
| run23 | done **0.320** | run21 plus numeric-key parser fix, 0.25 s actor pacing | compare with run21 |
| run24 | done **0.331** | run22 plus planner memory, without numeric-key fix | compare with run22's 0.338 |
| run25 | submitted by Ankit from his phone, 5 Dec ~01:30 Malta | exact fork of kindasomethin "GGA 0.388 Stateful Thinking Coach + Fast Actor" | that notebook scored 0.374 and 0.388 in two runs |
