# Game Agent: Run 3

**Result (26 Nov 2026): public score 0.313** (run 2: 0.320).

## What run 3 is

Run 2 (v2 Gemma 4 31B agent on unseen games, public scripted solvers on the 4 sample games) with three changes:

1. **A new agent layer, v3 (cell 2c, `v3_agent_cell.py`)**, built on top of v2:
   - **Key probe** (about 4 s per keyboard game): holds nothing, then each movement key, with a release and settle
     step between them, and measures what changes. Gemma's prompt then lists the keys that visibly do something and
     where the player probably is (found where several keys' effects overlap, so drifting enemies are ignored).
   - **Genre arms** picked from the brief: `sustain` keeps the genre's persistent input held under every Gemma reply
     (accelerate in racing, fire in shooters, forward in platformers); `reflex` aims the pointer at the biggest moving
     object every 200 ms and holds fire in mouse-aim shooters; `clicker` clicks Gemma's chosen target in fast bursts.
   - **Score learning:** Gemma reads the on-screen score every 6 s. Arms play in 20 s windows and the one that raises
     the score fastest gets the most time, with a re-try of the least-used arm every 4th window. If the score cannot
     be read, only plain Gemma (v2) plays. A best score flat for 60 s adds a "try something bolder" note to the prompt.
2. **A fix in v2 (`v2_agent_cell.py`):** the "screen has barely changed" hint used a whole-screen average, so small
   moving sprites did not count and Gemma was told it might be stuck during normal play. It now uses the fine grid.
3. **A preflight cell (`preflight_cell.py`)** that checks the GPU and all three inputs in 1 second and stops your own
   run with the exact fix, after one attempt ran on CPU with the solvers input missing.

`v3_smoke_cell.py` plays the v3 agent itself on all 4 sample games before submitting and prints what each layer
found (genre, arms, live keys, player position, whether the score was readable, reply times).

Tests: `python tests/test_v3.py` (uses the mock harness in `../run1/tests/mock`). They cover the probe finding only
the working keys and the player, the reflex arm aiming at a moving enemy, clicker bursts, arm switching on score,
staying on plain Gemma when the score is unreadable, the bold hint, failure handling and `V3_ENABLE = False` giving
exactly v2. About 3 ms per step for the code layer.

Kaggle inputs: the competition data; Models > Gemma 4 > Other > `gemma-4-31b-it-qat-w4a16-ct` > V2;
Notebooks > "GGA Public Solver" (version 11). Accelerator RTX Pro 6000, internet off.

## What the result says

| Run | Sample games | Unseen games | Public score |
| --- | --- | --- | --- |
| run 2 | scripted solvers | v2 Gemma | 0.320 |
| run 3 | scripted solvers | v3 (v2 + fix + probe + arms + score learning) | 0.313 |

Only the 12 unseen games changed between the two runs, so v3 moved their average by about -0.009
(0.007 x 16 / 12). That is close to the 0.001 to 0.01 the same notebook varies between runs, so one submission cannot
call it a loss, but it is clearly not a gain.

Likely costs, from the design (not yet measured):
- each score reading is a step where the agent only holds its last input (about 1 step in 15);
- the probe spends about 4 s per keyboard game holding single keys;
- the controller arms only run when the score is readable, so if Gemma often failed to read it, v3 paid these costs
  without the benefit.

## Next

1. Read the 3b smoke-test output to see which layers actually ran on the sample games.
2. Submit the run 3 notebook with `V3_ENABLE = False` (v2 plus the fix only). At 0.320 or above, the fix is fine and
   the v3 layers are the cost: re-enable them one at a time, probe first. Below 0.320, revert the fix.

Run 2 (0.320) stays the best and safest final pick for now.
