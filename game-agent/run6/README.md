# Game Agent: Run 6 (key probe only)

**Submitted:** 27 Nov 2026 about 08:05 Malta time. Kaggle notebook juniorak/gga-public-solver, version 8, named
"run6: probe only (V3 on, score+arms off)".

**Result:** 0.311 public. That is -0.006 vs run 4 (0.317, the same fix with v3 off), so the probe's own effect is slightly negative; offline eval1 also had it as neutral (-0.003). Verdict: keep the probe off.

## What changed vs run 3

Cell 2c settings: `V3_ENABLE = True`, `PROBE_ENABLE = True`, `SCORE_ENABLE = False`, `CONTROLLERS_ENABLE = False`.
Everything else as run 3 shipped it (the v2 "barely changed" fix stays in, `QUIET_HINT_S = 6.0`, `RUN_V3_SMOKE = True`).
So on unseen games this is v2 + the fix + the 2 s key probe, with its findings (live keys, player position) added to
Gemma's prompt. No score reading, no controller arms.

## Why

Run 3 (all v3 layers) scored 0.313, about 0.007 below run 2 / run 5 (0.320 / 0.321), and the noise check showed
run-to-run noise of only about 0.001. This run tests the probe on its own. Compare it with run 4 (0.317, same fix, v3
off): run 6 minus run 4 is the probe's effect.

## Smoke test (v3 on the 4 sample games, 45 s each, from the version 8 log)

The first look at the probe on real games:

| Game | Genre guess | Live keys found | Player at (0-999 grid) | Reply median / max |
| --- | --- | --- | --- | --- |
| asteroid_capitalist | shooter | ArrowLeft, ArrowRight | (527, 380) | 0.01 s / 2.77 s |
| blarglike | puzzle | none (turn-based: a held key is not a press) | none | 0.01 s / 0.62 s |
| cavebots | other | all 4 arrows (they scroll the camera) | (490, 542) | 0.55 s / 0.85 s |
| off_line | racing | all 4 arrows | (463, 521) | 0.00 s / 1.46 s |

0 refused actions on every game; the version ran cleanly in 388 s and wrote the placeholder `submission.parquet`.
