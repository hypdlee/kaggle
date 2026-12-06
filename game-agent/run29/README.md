# run29: speed measurement (no submission yet)

Kaggle Version 7 ("run29 speed test (FULL_COMMIT, think 4000)") of juniorak/gga-0-388-stateful-thinking-coach-fast-actor, saved Sun 6 Dec 2026 about 11:10 Malta time.

It is run27's code (128k coach context, thinking 4000) with two edits:

1. `FULL_COMMIT = True` in the config cell, so the model server also starts in the save run. In the competition rerun the server starts anyway, so this changes nothing there.
2. A new cell before "6. Submit" (`speed_test_cell.py`). It runs only when `FULL_COMMIT and not RERUN`, so never during scoring. It sends coach-sized requests to the server and prints `BENCH` lines: completion tokens, seconds and tokens per second for two short-prompt coach calls, one ~20k-token prompt, and one coach call while actor-style calls run alongside (MAXREQ=2). It then prints the server's `accept len` / `gen throughput` log lines, which show how well the draft model's guesses are accepted.

Purpose: learn the coach's real speed and the draft model's acceptance before changing `SPEC_STEPS` (now 3). The coach drops replies older than 75 s, and real-time games keep running while it thinks.

## Result (save run finished 6 Dec 2026, 898 s in total)

Server ready 684 s after notebook start. Coach calls use thinking 4000 + 600 reply tokens.

| Test | Prompt tokens | Completion tokens | Seconds | Tokens/s | Finish |
|---|---|---|---|---|---|
| coach 1, alone | 111 | 4600 | 33.1 | 139 | length |
| coach 2, alone | 111 | 3700 | 24.7 | 150 | stop |
| coach, ~18.5k-token prompt, alone | 18511 | 4600 | 37.7 | 122 | length |
| coach while actor calls run back to back | 111 | 4600 | 88.8 | 52 | length |

Actor calls during that last test: 666 calls, mean 0.11 s, max 3.8 s (about 7.5 calls a second, faster than the real actor's 0.25 s pace).

Server decode log during the shared phase: accept len 2.25 to 2.85 out of 4 (SPEC_STEPS=3), accept rate 0.42 to 0.62, total 91 to 115 tokens/s.

Reading:
- Alone, a 4000-thinking coach call takes 25 to 38 s, well inside the 75 s stale limit.
- With the actor calling back to back, the coach slows to about a third and the call takes 89 s, past the 75 s limit. The real actor calls less often, so the real slowdown is smaller, by an amount this test does not show.
- Two of the three solo calls used the whole 4600-token budget (finish=length), which in the game triggers an extra fallback call.
- The draft model is accepted about half the time (2.5 of 4 tokens). Raising SPEC_STEPS is not supported by this; the shared GPU between coach and actor matters more.


## run29b: realistic speed test (Kaggle Version 8, saved 6 Dec 2026 about 12:15 Malta time)

The first test's actor did not match the real one, so the result above could not show whether real coach replies go stale. Version 8 replaces the test cell (`speed_test_v2_inner.py`, run through `exec` in one line) with one that uses the notebook's own code paths:

- actor: `MANAGER.generate(SYSTEM_ACT, [screenshot], prompt, '', ACT_MAX_TOKENS=56, 'line')` with a 1024x576 screenshot, then a 0.25 s pause (`ACT_SECONDS`), as in `QwenAgent.step`;
- coach: `FlashNextBackend.generate(SYSTEM_PLAN, 4 images, text, 'SCREEN:', PLAN_MAX_TOKENS=1000, 'plan', None, convo)`, the stateful conversation with its fallback call, 4 calls in a row per setting;
- first 20 s actor alone, then 4 coach calls at COACH_THINK 4000 and 4 at 2000, the actor running throughout.

### Decision rule, written before the result

- Count coach calls over COACH_STALE_S = 75 s.
- If 3 or 4 of the 4 calls at thinking 4000 are over 75 s: the stale limit is throwing away coach work in real games. run30 = run27 (thinking 4000) with COACH_STALE_S = 150, submitted twice.
- If 2 of 4: borderline; run30 = the same change, but judged only on the average of two submissions.
- If 0 or 1 of 4: the stale idea is wrong and is dropped. The next change comes from Franzen's list instead (clearer action-and-result history, stale-state guard).
- Separately, if the actor's mean reply time while the coach thinks is more than double its time alone, the coach is also slowing the player, which is its own problem to fix.

## Version 7 was also submitted (6 Dec 2026, about 12:09 Malta time)

Version 7 ("run29 speed test (FULL_COMMIT, think 4000)") appears in the competition submissions list, submitted from Ankit's account at about 12:09 Malta time, without a description. In the competition rerun the speed-test cell does not run (`FULL_COMMIT and not RERUN` is False there), and `FULL_COMMIT` changes nothing in the rerun, so this submission plays exactly run27's code. Its score is a third reading of thinking 4000 alongside run27 (0.359) and run28 (0.353).
