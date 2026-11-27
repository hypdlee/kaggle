# Game Agent: Run 9 (512 px frames)

**Objective:** check on the leaderboard whether smaller frames for Gemma help, as offline eval2 suggested
(v2_img512 0.673 vs 0.594 for the mean of three 768 px runs on 19 hard jam games).

**What changed:** run 2's notebook (`run2/gga_run2_v2_plus_solvers.ipynb`, 0.320/0.321), one line in cell 2:
`IMAGE_SIDE = 512` (was 768). Everything else is identical: v2 Gemma agent on unseen games, public scripted solvers on
the 4 sample games, no v3 layers.

**Compare with:** run 2 (0.320) and run 5 (0.321, identical rerun). Leaderboard noise between identical runs has been
about 0.001, so a gap of 0.005 or more is a real effect.

**Result:** _pending._
