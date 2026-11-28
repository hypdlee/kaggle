# eval11: GGA Agent 0.360+ (v2 stack) with and without the repeat breaker

The public "GGA Agent 0.360+" (ozertuu v10, built on kozykappa's v2 stack: game-area crop, 1.5 s program commit,
input feedback credited to the right command, ACT_SECONDS 0.25) replaced the 0.339 agent we built on. Its public score
is 0.351 for ozertuu's run (kozykappa's run of the same stack: 0.360), against our best 0.333 (run11).

- `ozertuu_gga_0360_v10.ipynb`: the public notebook as pulled.
- `cell12_rb.py`: its cell 12 with one hook after the act reply is parsed (`ops = self._break_repeat(ops)` in act mode).
- `cell12b_v2.py`: the repeat breaker ported (v2 has no epoch or score readings: the game is tracked by its log deque,
  the stall warning is dropped, only the timing perturbation stays). Mock check: a model that always sends
  `hold Mouse 400 530 1000` gets 1000, 500, 1600, 700, 1300, 400, 1900, ...
- `gga_v2_eval.ipynb`: the eval notebook (v2 cells 0-30, then E1-E5); variants v2 / v2rb, seeds 1-3, 24 games, 2 min.

| Eval | Version | Started | Result |
|---|---|---|---|
| eval11 | 9 | 28 Nov 2026 18:25 | running (model ready 685 s, smoke 0.69, 24 games x 6 variants started) |
