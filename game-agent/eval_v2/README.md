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
| eval11 | 9 | 28 Nov 2026 18:25 | done: v2 0.619 / 0.660 / 0.644 (mean 0.641); v2rb 0.631 / 0.683 / 0.670 (mean 0.661). +0.020, positive on all 3 seeds (+0.012, +0.023, +0.026). 20,646 s. |

| eval12 | 10 | 29 Nov 2026 11:55 | done: v2 + repeat breaker + coach extras (cell 12d): **0.704 / 0.694 / 0.718, mean 0.705** vs eval11 v2rb 0.631 / 0.683 / 0.670 (0.661): +0.044, all 3 seeds positive (+0.073, +0.011, +0.048); +0.064 over the unchanged stack (0.641). |
| eval13 | gga-eval-b v1 | 29 Nov 2026 12:05 | stopped after start-up: no way to see whether coach calls worked; restarted as eval13b |
| eval13b | gga-eval-b v2 | 29 Nov 2026 12:25 | done: eval12 + coach conversation with thinking (12e, with no-thinking fallback): 0.711 / 0.686 / 0.716, mean 0.704 vs eval12 0.705. No gain. Thinking ran out of its 1,400-token budget in 253 of 592 coach calls (43%). |

## eval11 findings

- The repeat breaker still helps on the v2 stack, by less than on 0.339 (+0.020 vs +0.044), on every seed.
  Per game (mean of 3 seeds, rb minus v2): backspace_figadore +0.75, super_section +0.34, captain_katamov +0.23,
  lazer_car +0.17, roads +0.09; falling_down -0.43 (0 on all three rb seeds), bridge_the_gap -0.22, hyperspace -0.22,
  starship_toggle -0.14, lovely_drive -0.10.
- **Offline does not rank the stacks the way the leaderboard does.** v2 scores 0.641 offline against 0.667 for the
  0.339 agent (eval3), yet 0.351-0.360 on the public LB against 0.324. The jam-game eval is a fair test of a change to one
  stack (paired seeds), not of one stack against another.

## eval12 findings: coach extras +0.044

Per game, mean of 3 seeds, eval12 vs eval11 v2rb: falling_down 0.30 vs 0.00, bridge_the_gap 0.33 vs 0.00,
reverse_ground_battle 0.68 vs 0.49, starship_toggle 0.94 vs 0.79, lovely_drive 0.47 vs 0.37, dive_and_pick 1.00 vs 0.89,
far_from_ground_control 1.00 vs 0.88; loss on lazer_car 0.50 vs 0.81. The two games the repeat breaker had broken
(falling_down, bridge_the_gap) came back. Candidate run14 = run13 + cell 12d.

## eval13b findings: the running coach conversation adds nothing over eval12

Mean 0.704 vs 0.705. Per game it trades: better on bridge_the_gap (0.78 vs 0.33), lovely_drive (0.74 vs 0.47),
lazer_car (0.65 vs 0.50); worse on dive_and_pick (0.56 vs 1.00), falling_down (0.12 vs 0.30). About 8 coach calls per
2-minute game and 43% of thinking replies hit the token limit. The jam-game eval is only 2 minutes per game, so a
memory of earlier turns has little to build on; it may matter more if the hidden games run longer. Not adopted.

## The 2-minute eval was the wrong test (30 Nov)

The Data page: every game runs 10 minutes of game time, and the score is the best value reached. All evals so far
played 2 minutes, so they measured the opening of each game. That fits the evidence: offline gains that did not show
on the LB (runs 9, 13, 14) and an offline ranking of v2 below v8 that the LB reverses. The Data page also says an
unchanged resubmission typically moves 0.001-0.01, so run14 (0.317) vs run12 (0.332) is probably a real loss.

eval14 checks a 10-minute version against the LB before trusting it: 14 games that are not at the cap in 2 minutes,
seed 1, run12's agent (LB 0.332) in gga-qwen-eval and run14's agent (LB 0.317) in gga-eval-b, in parallel.
If it ranks run12 above run14, it becomes the test for changes; if not, the LB itself is the test.

## eval14 result (30 Nov): the 10-minute test does not match the LB either

| agent | LB | 10-min norm | 10-min norm3 |
|---|---|---|---|
| run12 (unchanged 0.360 stack) | 0.332 | 0.626 | 0.311 |
| run14 (+ repeat breaker + coach extras) | 0.317 | 0.703 | 0.307 |

On norm the 10-minute test ranks run14 far above run12, the opposite of the LB; on norm3 they tie. One seed, 14 games,
so noisy, but it does not confirm the LB order. The jam games are not a stand-in for the hidden games at any length.
From here the public LB is the only test: compare versions there, two or three submissions a day.
