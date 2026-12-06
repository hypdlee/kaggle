# run30: coach every 8 s, thinking 2000, 128k memory

Kaggle Version 9 ("run30 coach every 8s, think 2000, 128k") of juniorak/gga-0-388-stateful-thinking-coach-fast-actor, saved Sun 6 Dec 2026 about 13:35 Malta time.

Code = run26 (public 0.388 notebook with 128k coach context, CONVO_TRIM_AT 100000, CONVO_KEEP_PAIRS 8, COACH_THINK 2000) plus one change:

- `FlashNextBackend.timing['PLAN_EVERY_S']`: 15.0 -> 8.0 (the coach is asked every 8 s instead of every 15 s; while a controller plays it stays at CTL_PLAN_EVERY_S = 6 s).

Also back to normal: `FULL_COMMIT = False`, and the speed-test cell is removed.

Why (from run29b, game-like test): at thinking 2000 a coach call takes 5 to 15 s (mean 8.6 s), so with a 15 s period the coach sat idle about 40% of the time. The actor's reply time did not change while the coach worked (0.35 s alone, 0.36 s alongside), so asking more often costs the player nothing. Thinking 4000 (longer per round) has scored the same as 2000 (0.356 average of two vs 0.350), so this tests more rounds instead of longer rounds.

Plan: submit twice (run30a, run30b) and judge on the average against run26 (0.350) and run27/28 (0.356 average).

Save log (Version 9): clean, 27.5 s, model server not started (FULL_COMMIT off), no speed-test output, ends with "Loaded agent: Agent" and the placeholder submission.

Submissions:
- run30a: submitted Sun 6 Dec 2026 about 14:15 Malta time. Score pending.
- run30b: not yet. Kaggle allows 2 pending submissions per team, and two were scoring (Version 7 from about 12:09 and run30a). It goes in when one finishes.
