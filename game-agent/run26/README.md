# run26: the public 0.388 notebook with a longer coach memory

Base: kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor, version 2, the same notebook as run25
(`../run25/gga388_public_v2.ipynb` is its exact source). Only three numbers change:

| Setting | Cell | Was | Now |
|---|---|---|---|
| Server context, `CFG["CTX"]` | "2. Launch Qwen3.8-Flash-Next" | `64 * 1024` | `128 * 1024` |
| `CONVO_TRIM_AT` | "3. Model backends" | `44000` | `100000` |
| `CONVO_KEEP_PAIRS` | "3. Model backends" | `3` | `8` |

The reason: in Daniel Franzen's ARC-AGI-3 milestone 2 ablation, on the same model (Qwen3.8-Flash-Next) and GPU
(RTX PRO 6000), a 64k context scored 27.75 against 46.49 for 128k. That was the largest effect in his study. With
the coach called every 15-20 s, a 10-minute game probably fits in 100k tokens, so the coach should keep its whole
game history. A trim now keeps the last 8 exchanges instead of 3.

The risk is that GGA games run in real time, so a slower coach reply costs play time. The coach reuses its cached
prompt prefix, so each call only processes the new turn, and Franzen measured 95% of the 64k decode speed at 128k.

Wait for run25's score before reading run26's: run26 is only meaningful compared with run25.

## Submission

Saved on Kaggle as Version 5 ("run26 coach 128k") of juniorak/gga-0-388-stateful-thinking-coach-fast-actor, with thinking back at 2000 (the 128k context, trim at 100000 and keep 8 pairs are the only changes). The save log ended with "Loaded agent: Agent". Submitted once on Sat 5 Dec 2026, about 18:55 Oslo time. Score: 0.350 on the public board (Sun 6 Dec 2026), against 0.339 for the exact public copy (run25) and 0.374 / 0.388 for the author's runs of the same code. One run, so it is inside the noise (about 0.05) and not a proven gain or loss.

The first two saves (versions 2 and 3, run26 and run27) sat in Kaggle's GPU queue for over 30 minutes and were cancelled at Ankit's request, then run26 was saved again. Run27 (thinking 4000) has not been run; its notebook file is in run27/.
