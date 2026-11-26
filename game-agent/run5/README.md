# Game Agent: Run 5 (noise check)

**Submitted:** 27 Nov 2026 00:08 Malta time. No new version: the existing notebook version **Version 3** of
juniorak/gga-public-solver (run 2, which scored 0.320) was resubmitted unchanged, with the description
"run5: noise check, resubmit of Version 3 (run2, 0.320) unchanged. Measures run-to-run variation."

**Result:** _pending (about 6 h after submission)._

## Why

Runs 2, 3 and 4 scored 0.320, 0.313 and 0.317. All three sit within 0.007, inside the 0.001 to 0.01 the host says the
same notebook moves between runs, so none of the changes in runs 3 and 4 could be called a gain or a loss. Before
spending more submissions on single-flag tests, this run measures the noise directly with the identical notebook.

## How to read it

| Run 5 score | Meaning | Next |
| --- | --- | --- |
| within 0.005 of 0.320 | Noise is small; the run 3 and run 4 drops (0.007, 0.003) may be real but tiny | Continue the flag tests (runs 6 to 8) |
| more than 0.01 from 0.320 | Noise is as large as every effect seen so far | Stop single-flag tests; only changes expected to move the score by well over 0.01 are worth a submission |
