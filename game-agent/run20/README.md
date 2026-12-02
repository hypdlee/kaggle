# run20: the 0.339 notebook, unchanged, plus one cell that replays what scores

The Kaggle notebook is juniorak/gga-run20-0-339-base-replay-what-scores, version 1. I made it with Copy & Edit of
juniorak/gga-lb-0-360-6b9302 v1, which is run15 and scored 0.339 on the public board. I compared the SHA-256 of every
original cell with the run15 version, and they are all identical.

I added one code cell just before "6. Submit". Its exact text is in `cell12m_typed.txt`. That text packs the readable
source, `cell12m.py`, into a single line, because the Kaggle editor auto-indents multi-line code as you type it. The
cell prints `cell12m sha fe50a03f6b33`, so the log shows which code ran. The editor also left an empty code cell after
the agent cell. It does nothing.

## What the cell adds

Nothing in the original notebook is removed.

1. The coach already runs every 15 s or so. The cell also asks it for `SCOREBOX`, the position of the score number on
   the 0-999 grid.
2. On every step the agent compares that small area with the previous frame, on the CPU, with no model call. A change
   counts as a score event. The agent ignores scene changes, and it ignores boxes that change more than 25 times in
   10 s, such as timers.
3. Each score event credits every actor command sent 0.15 to 1.5 s before it. A command becomes the replay command
   when it has at least 4 sends, a credit rate at least 1.4 times the average model command, and a z-score of 3 or
   more. After that, every second actor turn sends it at once instead of waiting for the model.
4. The agent counts replayed sends separately, so a replay cannot raise its own credit. If a replayed command's own
   credit rate drops below the average after 10 replays, the agent stops replaying it for that game. It also stops
   all replays after 20 s without a score event.
5. The cell checks the agent's method signatures and prompt text first. If they differ from the code it was written
   for, it switches itself off and the agent runs exactly as the 0.339 notebook.

## Mock tests

`mock_test_replay.py` runs a fake game in which one command adds to the score 0.4 s later.

| Case | Base | With the cell |
|---|---|---|
| Space scores, seed 1 | 670 | 930 to 1370 |
| Space scores, seed 4 | 740 | 940 |
| Space scores, timer in the score area | 590 | 630 |
| Nothing scores, timer in the score area | 0, no replays | 0, no replays |
| Every command scores | 5980 | 5980 |
| Click scores, which the cell did not detect | 1440 | 1440, no replays |

These tests show that the mechanism works and did no harm in these cases. The offline jam-game eval has never
predicted the leaderboard, so the public board is the only real test.

## Log check of version 1, 2 Dec 2026

The run finished in 768 s. The log prints `cell12m sha fe50a03f6b33`, which matches `cell12m.py`, and `replay what
scores on`, which means the self-check passed. The agent loaded and the notebook wrote the placeholder submission.

The model weights took 674 s to precache this time. In run15 the model was ready at 510 s. So this save run reached
the serve cell while the model was still starting. Kaggle's disk speed caused that, not the added cell, which ran at
53 s and loads no files.

I submitted version 1 (submission.parquet) on 2 Dec 2026 at 07:55 Malta time, after Ankit said yes.

## Result

Public 0.315. That is below the run15 base at 0.339, by 0.024. The noise between identical runs of this notebook is about 0.02, so this addition at best did nothing and may have hurt.
