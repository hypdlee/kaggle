# run25: exact copy of the public 0.388 notebook

Ankit made this run himself from his phone, because Chrome on his computer stopped responding on Kaggle pages. He
used Copy & Edit on kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor (Pratham Jain), saved it with
Save & Run All without changing anything, and submitted its submission.parquet on 5 Dec 2026, around 01:30 Malta time.

Copy & Edit copies the latest version, which is version 2 of that notebook. Its author's best score, 0.388, was on
version 1. The description says two runs of the same notebook scored 0.374 and 0.388.

What the notebook adds to the 0.360 stack that run15 used: a coach with 2000 reasoning tokens per call; one cached
conversation per game, so the coach keeps its own earlier reasoning; a journal of its recent replies; a change image
and the frame before the last scene change; genre tips; menu and unstick probes mostly limited to the first 15 s; and
small Python controllers the coach can write for fast real-time games.

`gga_run25_ankit_copy.ipynb` is Ankit's saved copy (uploaded 5 Dec). Its 33 code cells are byte-identical to
`gga388_public_v2.ipynb`, the public source downloaded on 5 Dec (that download still had the author's older title
cell, so it is probably version 1, the one that scored 0.388). Only the title cell differs. The saved run did not load
the model: this notebook starts the model server only in the competition rerun, by design.

## Result

Public 0.339, the same as our best (run15). The author's two runs of this code scored 0.374 and 0.388, so three
runs of identical code span 0.339 to 0.388. One submission cannot tell apart changes smaller than about 0.05.
