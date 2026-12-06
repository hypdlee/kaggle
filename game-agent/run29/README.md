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

