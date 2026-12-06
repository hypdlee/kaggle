# run27: run26 plus a longer coach reasoning budget

run26 (128k coach context, trim at 100k, keep 8 exchanges) with one more number changed in "3. Model backends":
`COACH_THINK = 2000` becomes `COACH_THINK = 4000`.

The reason: both ARC-AGI-3 winners that ran our model let it reason at length. Tufa Labs used Qwen3.8-Flash-Next
with maximum reasoning, and Daniel Franzen kept the model's reasoning in its history. The coach runs in the
background, so a slower reply delays advice, not the actor. Replies stay valid for 75 s of game time
(`COACH_STALE_S`), and the request timeout is 150 s, so 2000 extra tokens fit easily.

The risk: the coach is called every 15 s (every 6 s while a controller plays). Longer replies mean fewer coach
updates per game.

Plan: submit run26 twice and run27 twice on the same day. The same code has scored 0.339, 0.374 and 0.388, so one
run each cannot separate them.

## Submission

Saved on Kaggle as Version 6 ("run27 coach 128k think 4000") of juniorak/gga-0-388-stateful-thinking-coach-fast-actor. It is run26 with one more change: coach thinking at 4000 instead of 2000. The save log ended with "Loaded agent: Agent". Submitted once on Sat 5 Dec 2026, about 19:40 Oslo time, about 45 minutes after run26. Score: 0.359 on the public board (Sun 6 Dec 2026). run26 scored 0.350, the public copy 0.339, the author's runs 0.374 and 0.388. One run each, inside the noise (about 0.05), so 4000 vs 2000 thinking is not separated yet.
