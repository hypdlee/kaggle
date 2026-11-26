# Experiment queue (Generalist Gaming Agent)

A scheduled task works through this file every 9 hours. Each cycle it records finished scores, then runs the first
`todo` row whose condition holds, as one new version of the Kaggle notebook **juniorak/gga-public-solver**
(the run 3 notebook: cells 2 = v2 agent, 2c = v3 agent, 2b = routing to the public sample-game solvers).

Only the settings named in a row change. Every other setting stays as run 3 shipped it:
`V3_ENABLE = True`, `PROBE_ENABLE = True`, `SCORE_ENABLE = True`, `CONTROLLERS_ENABLE = True` (all in cell 2c),
`QUIET_HINT_S = 6.0` (cell 2), `RUN_V3_SMOKE = True` (cell 3b).

Baseline to beat: **run 2 = 0.320** (same solvers, so any change comes from the 12 unseen games).
Scores move about 0.001 to 0.01 between runs of the same notebook, so treat gaps under 0.01 as ties.

| Run | Status | Condition | Settings (all others as listed above) | Question it answers |
| --- | --- | --- | --- | --- |
| run4 | submitted 26 Nov 17:39 | none | `V3_ENABLE = False` | Does the "barely changed" fix alone hold 0.320? |
| run5 | todo | none | `V3_ENABLE = True`, `PROBE_ENABLE = True`, `SCORE_ENABLE = False`, `CONTROLLERS_ENABLE = False` | Does the key probe alone help? |
| run6 | todo | none | `V3_ENABLE = True`, `PROBE_ENABLE = False`, `SCORE_ENABLE = True`, `CONTROLLERS_ENABLE = False` | Do score reading and the bold hint help (no controller arms)? |
| run7 | todo | none | `V3_ENABLE = False`, `QUIET_HINT_S = 99999.0` | Is any "barely changed" hint better than none? |
| run8 | todo | run5, run6 and run7 all scored | the best-scoring settings among runs 2 to 7, combined (each layer on only if its own run beat run 2 by at least 0.005) | Best combination |

Rules for the task:
- One submission per cycle, never more than 2 per day from this task (the daily limit is 5).
- If a version's log shows an error, a missing input, or no `wrote placeholder ... submission.parquet` line, do not
  submit it; mark the row `failed: <reason>` and stop.
- When every row is done, stop submitting and write a summary in `RESULTS.md` with the recommended 2 final picks.
