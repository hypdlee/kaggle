# Game Agent: Run 2

**Result (26 Nov 2026): public score 0.320.**

## What run 2 is

Run 1 (the v2 Gemma 4 31B agent, see `../run1`) plus one new cell, **2b**, that routes the 4 sample games to the
public scripted solvers from the notebook "GGA Public Solver" by Tong Hui Kang (version 11, Apache 2.0). Every other
game still plays the v2 Gemma agent, unchanged from run 1.

- `gga_run2_v2_plus_solvers.ipynb`: the submitted notebook (outputs cleared).
- `c2b_router.py`: the routing cell on its own.

Kaggle inputs: the competition data; Models > Gemma 4 > Other > `gemma-4-31b-it-qat-w4a16-ct` > V2;
Notebooks > "GGA Public Solver" (version 11). Accelerator RTX Pro 6000, internet off.

The routing cell copies the attached notebook's `solvers/` folder, imports its dispatcher, and wraps the v2 agent as
the fallback for every game that is not a sample game. If the solvers input is missing, your own run stops with fix
steps; the competition rerun falls back to v2 on every game instead of crashing.

## Why run 2 was built

The private leaderboard contains none of the 4 sample games, so only the agent for unseen games decides the final
rank. "GGA Public Solver" scores 0.325 with the same solvers and Qwen3.8-Flash-Next 125B on the unseen games. With the
4 sample games played identically, the gap between the two runs measures Gemma v2 against Qwen on the 12 unseen
games of the public board.

## What the result says

| Run | Sample games | Unseen games | Public score |
| --- | --- | --- | --- |
| run 1 | v2 Gemma | v2 Gemma | 0.134 |
| run 2 | scripted solvers | v2 Gemma | 0.320 |
| GGA Public Solver V11 | scripted solvers | Qwen 125B | 0.325 |

1. **Gemma v2 and Qwen 125B are tied on unseen games.** 0.320 vs 0.325 is within the 0.001 to 0.01 that the same
   notebook moves between runs.
2. **The solvers are worth about 0.19 on the public board** (0.320 vs 0.134), and nothing on the private board.
3. **Estimated unseen-game score of v2: about 0.09 to 0.18, most likely around 0.15.** The public score is
   (4 sample + 12 unseen) / 16. Run 1 and run 2 share the unseen-game agent, so their difference is the solvers' gain
   on the 4 sample games: 4 x (solvers - Gemma) / 16 = 0.186. A per-game score cannot exceed 1, which bounds the
   unseen-game average between 0.093 and 0.18; if Gemma scores about 0.1 on the sample games, it is about 0.15.
   This is the number to beat, since it is roughly what the private board will measure.

## Next

Run 3 adds the v3 layers (key probe, genre controller arms, on-screen score reading with arm selection) and fixes a
v2 bug that told Gemma "the screen has barely changed" while small sprites moved. Run 3 minus 0.320 is the v3 effect on
unseen games.
