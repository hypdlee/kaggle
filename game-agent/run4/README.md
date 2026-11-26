# Game Agent: Run 4

**Submitted:** 26 Nov 2026 17:39 (Kaggle notebook juniorak/gga-public-solver, version 7, named "run4: v2 + fix, V3_ENABLE False"). The version ran cleanly in 355 s: `V3_ENABLE=False` confirmed, solvers loaded, 0 refused actions, placeholder `submission.parquet` written.

**Result (26 Nov 2026): public score 0.317.**

Run 2 scored 0.320 and run 3 scored 0.313, so the "barely changed" fix alone is a tie with run 2 (-0.003), and the v3
layers on top of it are a tie too (-0.004). All three runs sit within 0.007 of each other, which is inside the 0.001 to
0.01 the host says the same notebook moves between runs. None of these changes made a measurable difference on the
12 unseen games, in either direction.

## What run 4 is

The run 3 notebook with two settings changed:

- `V3_ENABLE = False` in cell 2c: the v3 layers (key probe, genre arms, score reading) are off, so unseen games play
  plain v2.
- `RUN_V3_SMOKE = False` in cell 3b: nothing to smoke-test with v3 off.

So the only difference from run 2 (0.320) is the v2 fix carried in run 3: the "screen has barely changed" hint now
uses the fine grid, so small moving sprites count as gameplay instead of a stuck screen.

Checked before saving: every code cell compiles, and with the solvers routed in, unseen games run with no probe, no
score reads and no arm switching (plain v2 behaviour).

Kaggle inputs: the competition data; Models > Gemma 4 > Other > `gemma-4-31b-it-qat-w4a16-ct` > V2;
Notebooks > "GGA Public Solver" (version 11). Accelerator RTX Pro 6000, internet off. The preflight cell checks them.

## Why

Run 3 scored 0.313 against run 2's 0.320. Run 3 changed two things at once (the v2 fix and the v3 layers), so run 4
separates them.

## How to read the result

| Run 4 score | Meaning | Next |
| --- | --- | --- |
| 0.320 or above | The fix is fine; the v3 layers cost the points | Re-enable v3 one layer at a time, probe first |
| Below about 0.31 | The fix itself hurt | Revert the fix and keep run 2 |

Scores move by about 0.001 to 0.01 between runs of the same notebook, so a gap under about 0.01 is not decisive.
