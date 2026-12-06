# Results (Generalist Gaming Agent)

Public scores; the public board is 4 sample games + 12 unseen games. The private board (final rank) is 16 other
unseen games, so the unseen-game agent is what matters. Runs 2 onwards use the same public solvers on the sample
games, so differences between them come from the unseen games only.

| Run | Submitted | Unseen-game agent | Public score | Folder |
| --- | --- | --- | --- | --- |
| run1 | 25 Nov | v2 Gemma 4 31B (also plays the sample games) | 0.134 | `run1` |
| run2 | 25 Nov | v2 | **0.320** | `run2` |
| run3 | 26 Nov | v3 (v2 + fix + probe + genre arms + score learning) | 0.313 | `run3` |
| run4 | 26 Nov 17:39 | v2 + "barely changed" fix (`V3_ENABLE = False`) | 0.317 | `run4` |
| run5 | 27 Nov 00:08 | v2, identical to run 2 (Version 3 resubmitted, noise check) | **0.321** | `run5` |
| run6 | 27 Nov 08:05 | v2 + fix + key probe only | 0.311 | `run6` |

At this early stage the best final pick was run 2's notebook (Version 3):
0.320 and 0.321 on two submissions (runs 2 and 5). The current best is run 15 at 0.339.

**Reading runs 2 to 5:** the noise check (run 5) resubmitted run 2 unchanged and scored 0.321 vs 0.320, so
run-to-run noise is about 0.001. Against the run 2 / run 5 average (0.3205): full v3 (run 3, 0.313) is about -0.007,
likely a small real loss, and the "barely changed" fix alone (run 4, 0.317) about -0.0035, possibly a small loss.
Next: test each v3 layer alone (runs 6 and 7) and the no-hint variant (run 8).

## Evidence from other public work (27 Nov)

From alex chilton's measured notebook ("GGA 0.326 | Start Step + Qwen + Coach: Measured"):
- **A faster, smaller model loses:** Gemma 4 26B-A4B scored 0.036 on the board vs 0.091 for the 31B (0.46 s vs
  0.87 s per reply in his setup). Dropped from our plan.
- **Reply delay is expensive:** a perfect scripted off_line player scores 0.825 with no delay, 0.259 with 0.4 s,
  0.118 with 1.25 s. Points to keeping inputs flowing while the model thinks (multi-step replies), not a weaker model.
- **The start step generalises:** +0.18 on 11 jam games with a small Gemma.
- Measured null: restart handler, score read from a model-chosen crop, re-aiming clicks on the newest frame.

Next tool: `eval/` scores agent variants offline on 12 unseen-style jam games before they cost a submission.

## Offline eval 1 (27 Nov 2026)

12 open jam games, 2 min each (see eval/README.md): v2 0.689, v2_probe 0.686, v3_full 0.659. Confirms v3_full hurts and the probe alone is neutral; v2 stays the base.

## Run 6 verdict (27 Nov 2026)

The key probe alone scored 0.311: -0.006 vs run 4 (same fix, v3 off) and about -0.01 vs run 2/run 5 (0.320/0.321).
Offline eval1 had it at -0.003 (neutral). Both point the same way, so the probe stays off. The best submission is still
run 2's notebook (Version 3), 0.320/0.321.

## Offline eval 2 (27 Nov 2026)

19 hard jam games: v2 0.552, v2_rep 0.617 (noise is about 0.06), v2_img512 0.673, v2_noquiet 0.614. 512 px frames
gain on four stable puzzle/arcade/racing games and lose a little on two shooters: the first candidate worth a
submission. The quiet hint does nothing.

| run9 | 27 Nov 14:55 | run 2 notebook + IMAGE_SIDE 512 (solvers from own notebook output) | 0.319 | `run9` |

## Run 9 verdict and a lesson about noise (27 Nov 2026)

512 px frames scored 0.319, a tie with run 2 (0.320/0.321), so the offline +0.08 was not real. Greedy decoding
makes identical reruns near-copies of each other, so repeating a run exactly underestimates noise both offline and on
the leaderboard. Any setting change is effectively a new random draw. Runs 2, 4, 5, 6 and 9 (0.311 to 0.321) are
probably all the same agent within noise. Small setting tweaks are not where the next gain is.

Changes to the eval before trusting it again: give each baseline repeat a small random perturbation (for example a
different start delay per game) so repeats differ the way a real change does, and run 3 such repeats to get the
actual spread.
| run10 | 27 Nov 21:25 | fork of public GGA Agent 0.339+ (Qwen3.8-Flash-Next) | 0.324 | `run10` |

## Offline eval 3 (28 Nov 2026): Qwen agent, 3 seeds

Public Qwen agent on 24 jam games: 0.649, 0.635, 0.717 (mean 0.667, sd 0.044). On the 19 hard games it scores 0.583,
level with our Gemma agent's 0.594: the model swap alone is not a step change. Real single-run noise is about 0.045 sd,
so only large effects (0.07+ with 3 seeds each) can be detected offline. Next: per-game logs of the games both agents
fail, to find systematic failures.

## Offline eval 6 (28 Nov 2026): repeat breaker

Qwen agent + repeat breaker (cell12b): 0.711 over 3 seeds vs 0.667 for the public agent on the same seeds (+0.044,
about 1.7 standard errors; norm3 0.394 vs 0.352). Gains on the timing and loop games it targets, small losses on some
racing and shooter games. Kept.

## eval9 (28 Nov): arbitration between the code policy and the plain agent

24 jam games, 2 min, seeds 1-3: 0.656 / 0.683 / 0.603, mean 0.647, vs 0.711 for the repeat breaker alone (eval6) and
0.667 for the public agent (eval3). Not a candidate for submission. Details in eval_qwen/README.md.

## run11 (28 Nov): public 0.333

Repeat breaker on top of the public Qwen agent: 0.333 vs 0.324 for run10. Our best so far; the direction matches offline eval6 (+0.044), the size is smaller, as expected with 16 games and run-to-run noise.

## eval10 (28 Nov): code policy only when the plain agent is stuck

0.636 / 0.671 / 0.713, mean 0.673 vs 0.711 for the repeat breaker alone. Not a candidate. run11 (0.333) stays best.

## eval11 (28-29 Nov): 0.360 stack (v2) with and without the repeat breaker

v2 0.641, v2 + repeat breaker 0.661 (+0.020, all 3 seeds positive). Offline ranks v2 below the 0.339 agent (0.667) even
though v2 is better on the public LB: use the offline eval only to compare changes on the same stack.

## run12 (29 Nov): unchanged 0.360 stack scores 0.332

Three public runs of the same agent: 0.360, 0.351, 0.332. Leaderboard noise between runs of one agent is about
+-0.015, as large as every gain we have measured (run11 vs run10 +0.009). Single submissions cannot rank close variants.

## run13 (29 Nov): 0.360 stack + repeat breaker scores 0.322

vs 0.332 for run12. Public scores of our last four submissions: 0.324, 0.333, 0.332, 0.322, all one cluster.
Nothing we have changed moves the public score beyond the noise; the gap to the top (0.475) needs a different approach.

## eval12 (29 Nov): coach extras (frame before a scene change, difference image, kept lessons)

0.704 / 0.694 / 0.718 (mean 0.705) vs 0.661 for the same stack with the repeat breaker: +0.044, every seed positive.
Largest offline gain on the v2 stack so far. Prepared as run14.

## eval13b (29 Nov): coach as one running conversation with thinking

0.704 vs 0.705 for eval12 without it. No gain on 2-minute games; not adopted. run14 (eval12's agent) is the candidate.

## run14 (29 Nov): 0.317

Offline +0.044 (all 3 seeds) became 0.317 on the public LB, the lowest of the three v2 runs. Three times now an offline
gain on the jam games has not shown on the leaderboard (run9, run13, run14), and the jam eval ranked v2 below v8 while
the LB ranks it above. The jam-game eval does not predict the leaderboard and should no longer decide submissions.

## eval14 (30 Nov): 10-minute games

run12 agent 0.626 (norm3 0.311), run14 agent 0.703 (norm3 0.307); LB says 0.332 vs 0.317. The offline jam-game test
does not predict the LB at 2 or 10 minutes. Decisions move to the LB.

## run15 (1 Dec): exact copy of the 0.360 notebook scores 0.339

The identical notebook: 0.360 (kozykappa) and 0.339 (us). So on the real board one agent's runs spread at least ~0.02,
more than the Data page's 0.001-0.01. All our v2-stack runs (0.317-0.339) and the public ones (0.351, 0.360) are one
cluster. The server setup is not the explanation, and no change we made is distinguishable from luck with single
submissions. Best so far: run15, 0.339.

## run16 / run17 (1 Dec): analyst writing a real-time controller

run16 (reasoning on) 0.301, run17 (reasoning off, more rounds) 0.314. Both below the old agent (0.317-0.339). The
controller takes over most ticks once installed, including in games where it plays badly (eval15: falling_down and
hyperspace 0 with the controller on 75% / 50% of ticks), and nothing hands the game back when it makes no progress.

## run18 / run19 (1-2 Dec): reflexes 0.311, hand-back controller 0.293

All four analyst designs (run16-19: 0.301, 0.314, 0.311, 0.293) score below the plain 0.360 agent (run15 0.339,
run12 0.332). What they share: the analyst replaces the tuned background coach and keeps a model request running
all the time next to the actor on a server limited to 2 concurrent requests. Best so far remains run15, 0.339.

## run20 (2 Dec): 0.339 notebook + replay what scores, 0.315

Below the 0.339 base by 0.024. One submission per variant does not establish
whether score-gated replay caused the difference.

## Runs 21-24 (3 Dec)

| Run | Candidate | Public score / status |
| --- | --- | --- |
| run21 | Run20 with replay disabled, 0.25 s actor pacing | 0.326 |
| run22 | Run21 with 0.20 s actor pacing | 0.338 |
| run23 | Run21 with numeric-key parser fix, 0.25 s actor pacing | 0.320 |
| run24 | Run22 plus planner-memory ablation; numeric-key fix excluded | 0.331 |

Run15 remains the best verified submission at **0.339**. Run22 is 0.012 above
Run21, but one score each does not prove that faster pacing caused the gain.
Run23 is 0.006 below Run21; it also differs from Run22 in pacing, so its
0.018 deficit cannot be attributed to the numeric-key fix. A controlled next
comparison is Run22 with only that fix added, with repeats to assess variation.

Run24's initial RTX Pro 6000 notebook run succeeded; its competition
submission is a separate hidden-game rerun, which scored **0.331**, 0.007
below Run22's 0.338. One run each cannot establish whether the memory change
caused the difference. Its bounded action/screen-change
and unverified-hypothesis memory is an experiment, not evidence of a score
gain. The candidate passed focused local tests with mocked model responses;
those tests are not gameplay evaluation.

## run25 (5 Dec): exact copy of the public 0.388 notebook, 0.339

Same as run15. The author got 0.374 and 0.388 with the same code, so the spread between runs of one notebook is about 0.05. Single submissions cannot measure smaller effects.

## run26 result (6 Dec 2026)
run26 (128k coach context, thinking 2000): public 0.350. Run25 (same notebook without the change) scored 0.339; the author's runs scored 0.374 and 0.388. One run each, so no conclusion yet.

## run27 result (6 Dec 2026)
run27 (128k coach context, thinking 4000): public 0.359. run26 (thinking 2000): 0.350. One run each, so no conclusion.

## run28 result (6 Dec 2026)
run28 (exact repeat of run27, thinking 4000): public 0.353. run27 + run28 average 0.356 (0.359, 0.353). run26 (thinking 2000) 0.350, run25 (64k public copy) 0.339. The two identical runs differ by only 0.006 this time. Thinking 4000 vs 2000 is not separated; the 128k variants all sit 0.011 to 0.020 above our one 64k run.
