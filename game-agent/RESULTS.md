# Results (Generalist Gaming Agent)

Public scores; the public board is 4 sample games + 12 unseen games. The private board (final rank) is 16 other
unseen games, so the unseen-game agent is what matters. Runs 2 onwards use the same public solvers on the sample
games, so differences between them come from the unseen games only.

| Run | Submitted | Unseen-game agent | Public score | Folder |
| --- | --- | --- | --- | --- |
| run1 | 25 Nov | v2 Gemma 4 31B (also plays the sample games) | 0.134 | `run1` |
| run2 | 25 Nov | v2 | **0.320** | `run2` |
| run3 | 26 Nov | v3 (v2 + fix + probe + genre arms + score learning) | 0.313 | `run3` |
| run4 | 26 Nov 17:39 | v2 + "barely changed" fix (`V3_ENABLE = False`) | pending | `run4` |

Current best final pick: **run 2 (0.320)**.

Estimated unseen-game strength of v2: about 0.15 (range 0.09 to 0.18), from runs 1 and 2 (see `run2/README.md`).
