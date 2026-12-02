# run20: the 0.339 notebook, unchanged, plus one cell ("replay what scores")

Kaggle notebook: juniorak/gga-run20-0-339-base-replay-what-scores, version 1. Made with Copy & Edit of
juniorak/gga-lb-0-360-6b9302 v1 (run15, public 0.339). Every original cell is byte-identical (checked by SHA-256 of
each cell against the run15 version). One code cell was added just before "6. Submit"; its exact text is
`cell12m_typed.txt` (the readable source, `cell12m.py`, packed into one line so it could be typed into the editor
without auto-indent damage; the cell prints `cell12m sha fe50a03f6b33` so the log proves which code ran). An empty
code cell was also left after the agent cell by the editor; it does nothing.

## What the cell adds (nothing is removed)

1. The coach, already called every ~15 s, is also asked for `SCOREBOX`: where the score number is on the 0-999 grid.
2. Each step (CPU only, no model call) the agent compares that small area with the last frame. A change is a
   score event (scene changes, and boxes that change more than 25 times in 10 s, such as timers, are ignored).
3. Each actor command sent 0.15-1.5 s before a score event is credited. When one command is credited clearly
   more often than the average model command (z >= 3 and >= 1.4x the average rate, at least 4 sends), every
   second actor turn replays it at once instead of waiting for the model.
4. Replays never vote for themselves (tallied apart). A replayed command whose own hit rate falls below the
   average after 10 replays is dropped for that game. Nothing is replayed after 20 s without a score event.
5. If the agent cell is not the one this was written for (method signatures, prompt text), the add-on switches
   itself off and the agent is exactly the 0.339 notebook.

## Mock tests (mock_test_replay.py: a fake game where one command scores 0.4 s later)

| Case | Base | With add-on |
|---|---|---|
| Space scores, seed 1 | 670 | 930-1370 |
| Space scores, seed 4 | 740 | 940 |
| Space scores, timer in the score area | 590 | 630 |
| Nothing scores, timer in the score area | 0 (no replays) | 0 (no replays) |
| Every command scores | 5980 | 5980 |
| Click scores (not detected) | 1440 | 1440 (no replays) |

These only show the mechanism works and does no harm in the cases tried. The offline jam-game eval has not predicted
the leaderboard, so the board is the only real test.

## Log check (version 1, 2 Dec 2026)

Successfully ran in 768 s. `cell12m sha fe50a03f6b33` (matches cell12m.py) and `replay what scores on` (the self-check
found the agent cell it was written for). Agent loaded, placeholder written. This run's model weights took 674 s to
precache (run15: ready at 510 s), so the save run reached the serve cell with the model still starting; that is
Kaggle disk speed, not the added cell (which ran at 53 s and loads no files).

Submitted 2 Dec 2026 07:55 Malta time with Ankit's yes (version 1, submission.parquet).
