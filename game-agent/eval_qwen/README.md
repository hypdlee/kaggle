# Offline eval for the Qwen3.8-Flash-Next agent

Kaggle notebook: **juniorak/gga-qwen-eval** (a copy of our fork of "GGA Agent 0.339+", so it carries all the Qwen
inputs), plus Datasets > "GGA Open Jam Games Test Set" (alexchilton).

`gga_qwen_eval.ipynb` = cells 1 to 30 of `ozertuu_gga_0339_v8.ipynb` (the public notebook, unchanged: SGLang server,
backend, agent, scripted solvers, routing), then:

| Cell | File | What it does |
|---|---|---|
| E1 | `e1_setup.py` | copies the jam games and harness to /tmp, waits for Chromium and for the model server |
| E2 | (writefile) | copies of cells 9, 12, 18, 30 and `agent_qwen_remote.py` into /tmp/gga_qwen |
| E3 | `e3_smoke.py` | one 20 s game; stops if the agent never reaches the model |
| E4 | `e4_run.py` | variants x every non-trivial scored game, 2 min each |
| E5 | `e5_report.py` | per-game tables (norm, and norm3 capped at 3x the reference), means, seed spread |

`agent_qwen_remote.py` runs in each game's process: it rebuilds the agent from those cells with the server-launch
helpers stubbed out (the server already runs in the notebook), applies `GGA_FLAGS`, logs every model call with its
time, and with `GGA_JITTER_SEED` starts each game with a seeded random 0 to 1 s wait.

**Why seeds:** the model decodes greedily, so an exact rerun replays itself almost move for move and hides the noise
(see run9/README.md). A random start delay makes repeats diverge the way a real change does, so the spread across
seeds is the real noise floor. A change counts only if it beats that spread.

## Runs

| Run | Version | Started | Status |
|---|---|---|---|
| eval3 | 1 | 27 Nov 2026 21:10 | done in 2.9 h, clean: 72 games all ok, about 3,770 model calls per run, 0 errors, 0.60 s per call |

## eval3 results: the public Qwen agent, 3 seeds, 24 games, 2 min each

| Game | Genre | s1 | s2 | s3 | Qwen mean | Gemma v2 mean (eval2, 3 runs) |
|---|---|---|---|---|---|---|
| far_from_ground_control | Action | 1.00 | 1.00 | 1.00 | 1.00 | 0.79 |
| gauntlet_13c | Action | 1.00 | 1.00 | 0.50 | 0.83 | 1.00 |
| pulse | Action | 0.75 | 1.00 | 1.00 | 0.92 | (saturated) |
| cat_out | Adventure | 1.00 | 1.00 | 1.00 | 1.00 | (saturated) |
| bridge_the_gap | Arcade | 0.33 | 0.33 | 0.33 | 0.33 | 0.33 |
| dive_and_pick | Arcade | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hyperspace | Arcade | 0.00 | 0.44 | 0.00 | 0.15 | 0.11 |
| stay_off_the_line | Arcade | 1.00 | 1.00 | 1.00 | 1.00 | (saturated) |
| backspace_figadore | Platformer | 0.00 | 0.00 | 0.50 | 0.17 | 1.00 |
| boing_kat | Platformer | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 |
| falling_down | Platformer | 0.86 | 0.00 | 0.00 | 0.29 | 0.00 |
| glitched_15 | Puzzle | 0.75 | 0.25 | 0.25 | 0.42 | 0.25 |
| terraform | Puzzle | 0.25 | 0.00 | 0.08 | 0.11 | 0.17 |
| lazer_car | Racing | 0.39 | 0.50 | 0.84 | 0.58 | 0.62 |
| lovely_drive | Racing | 0.86 | 0.35 | 1.00 | 0.74 | 0.45 |
| rainbow_dash | Racing | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| roads | Racing | 1.00 | 1.00 | 1.00 | 1.00 | (saturated) |
| junojs | Shooter | 0.88 | 0.35 | 0.97 | 0.73 | 0.38 |
| radius_raid | Shooter | 1.00 | 1.00 | 1.00 | 1.00 | (saturated) |
| reverse_ground_battle | Shooter | 0.63 | 0.37 | 0.63 | 0.54 | 0.68 |
| sopwith_back | Shooter | 0.00 | 0.36 | 0.36 | 0.24 | 0.43 |
| starship_toggle | Shooter | 0.82 | 0.88 | 0.74 | 0.81 | 0.43 |
| super_section | Shooter | 0.00 | 1.00 | 1.00 | 0.67 | 0.96 |
| captain_katamov | Strategy | 0.03 | 0.41 | 1.00 | 0.48 | 0.76 |
| **Mean, 24 games** | | **0.649** | **0.635** | **0.717** | **0.667 (sd 0.044)** | |
| **Mean, 19 hard games** | | 0.568 | 0.539 | 0.642 | **0.583 (sd 0.053)** | **0.594 (sd 0.037)** |

norm3 (capped at 3x the reference): 0.310, 0.367, 0.377, mean 0.352 (sd 0.036).

What it says:

- **Real noise is large.** One run's mean moves by about 0.045 (sd) between seeds; the three seeds span 0.635 to 0.717.
  Comparing one run of A with one run of B, a gap under about 0.12 means nothing; with 3 seeds each, under about 0.07.
- **On the 19 hard games, the Qwen agent is not better than our Gemma agent** (0.583 vs 0.594, inside the noise).
  On the leaderboard the Qwen lineage sits about 0.01 to 0.02 above our Gemma runs, also within noise. A faster model
  alone is not what separates the top of the leaderboard.
- **The two agents fail on different games.** Gemma clears backspace_figadore (1.00 vs 0.17) and holds super_section
  and sopwith_back; Qwen is better on starship_toggle, junojs, lovely_drive and falling_down.
- **Both are stuck on the same few games:** bridge_the_gap (0.33 in all six runs: same raw score, the mechanic is
  never found), hyperspace, terraform. These look like systematic failures worth reading logs for.
- **All-or-nothing games dominate the noise:** super_section, captain_katamov, falling_down, backspace_figadore swing
  between 0 and 1 across seeds.
| eval4 | 2 | 28 Nov 2026 00:05 | done: 8 weakest games, 1 seed, mean 0.150 (bridge 0, hyperspace 0, terraform 0.11, backspace 0, sopwith 0, glitched 0.25, falling 0, super_section 0.85). **Model ready only at 1,599 s.** The saved logs hold only final scores, so no behaviour to read. |
| eval5 | 3 | 28 Nov 2026 01:00 | done: 8 weakest games with traces, mean 0.373 (model ready at 384 s). Findings below. |

## Finding: model start-up time varies from 7 to 27 minutes

Flash-Next was ready at 404 s (eval3), 751 s (run10's notebook) and 1,599 s (eval4). Nearly all of it is reading about
185 GB of weights from /kaggle/input, whose speed varies between machines (585 MB/s vs 275 MB/s and slower). The
notebook starts the competition server at 13 min whether or not the model is ready; until it is, the agent only plays
scripted probes. A slow machine in the rerun therefore costs the first game or two, and this is a likely cause of part
of the spread in the public lineage's scores (0.330 to 0.339 for the same code).

## eval5 findings: why the weak games fail (from per-step traces)

The 8 weak games averaged 0.274, 0.298, 0.315 (eval3 seeds), 0.150 (eval4), 0.373 (eval5): about 0.28 with 0.08 sd per run.

1. **Open-loop timing.** The model writes timed programs and never adapts the numbers to what happened.
   - bridge_the_gap (hold the mouse to grow a bridge): it sends `hold Mouse 400 530 1000` again and again; the bridge
     length depends only on the hold time, the game ends, and the next try uses the same 1000 ms. Score 0.
   - hyperspace (click to switch lanes and dodge): `click; wait 300; click; wait 300; ...` at a fixed rhythm, blind to
     where the red enemies are. Score 0.
   - falling_down (steer by moving the mouse beside the hero, click to jump): fixed move/click patterns. Score 0.
2. **Loops.** glitched_15 (sliding puzzle) repeats the same four clicks (`click 600 550; click 600 450; click 600 350;
   click 500 350`) many times; the moves cancel out.
3. **Unusable replies.** Some act replies are prose (`Click the Restart button at (645, 763) to start a new game.`)
   instead of a command line, which wastes a turn.
4. Not failures of the start step: every game got past its title screen.

Changes that should generalise (not tied to these games):
- **Break repeats:** when the same program is sent 3 or more times in the last 8 turns, change its durations
  (hold/wait milliseconds) by a seeded factor in 0.4 to 1.8, so timing-based games search the parameter instead of
  retrying it; and tell the model the program is banned until something changes.
- **Rescue prose replies:** if a reply has no command but names coordinates, turn "click ... (x, y)" into `click x y`.
- Later, if these help: a fast closed-loop reflex for one-button timing games, which the model is too slow to play.
| eval6 | 4 | 28 Nov 2026 01:55 | done: repeat breaker, 24 games, seeds 1-3: **0.697, 0.712, 0.724 (mean 0.711)** vs eval3 0.649, 0.635, 0.717 (0.667) |

## Repeat breaker (candidate change 1)

`cell12b.py` plus a two-line hook in `cell12_rb.py` (the public cell 12 with `ops = self._break_repeat(ops)` after the
act reply is parsed). Off with `REPEAT_FIX=0`. Unit-checked: repeats 3+ of `hold Mouse 400 530 1000` become 500,
1600, 700, 1300 ms; no change while the score rises; resets each game; click-only programs untouched (they get the
prompt warning instead, only when the score has stalled).

Because eval6 uses the same seeds as eval3, a game where the breaker never fires replays eval3's run almost exactly, so
per-game differences point at the change rather than at noise.
| eval7 | 5 | 28 Nov 2026 04:00 | done: code-policy agent pilot (cell12c v1), 14 games, seed 1: **0.707** (eval3 on the same 14 games: seed 1 0.729, 3-seed mean 0.681). Within noise. |
| eval8 | 6 | 28 Nov 2026 04:50 | done: policy v2, 14 games, seed 1: **0.716** (norm3 0.323) |

## Code-policy agent: pilot findings (eval7)

- Qwen writes valid controllers: 9 to 13 per game, about 5 s each, no rejections seen in the digest; the policy acted
  on most steps (roads 556 of 565 steps, pulse 496 of 526, far_from_ground_control 393 of 453).
- The controllers are sensible: find the restart button, measure the buildings in bridge_the_gap, track the player.
- **Perception gap:** objects were connected areas of any non-background colour, so a dot on a track merged with the
  track. In hyperspace the model wrote that the object list "only shows one large object ... the small dots aren't
  being detected". v2 labels each colour separately (red and green dots on a white figure-8 are now separate objects,
  tracked at 190 units/s against a true 187).
- **Format:** with no room to reason, the model put its analysis in the SCORE line. v2 adds THINK first and only
  accepts a short numeric SCORE.
- roads: 392 of 565 steps sent no input (`""`); v2's prompt says "" means doing nothing.

## eval6: repeat breaker vs eval3 (same seeds)

| | s1 | s2 | s3 | mean | norm3 mean |
|---|---|---|---|---|---|
| eval3 public agent | 0.649 | 0.635 | 0.717 | 0.667 | 0.352 |
| eval6 + repeat breaker | 0.697 | 0.712 | 0.724 | **0.711** | **0.394** |
| paired difference | +0.048 | +0.077 | +0.007 | +0.044 | +0.042 |

About 1.7 standard errors: likely real, not proven. Per game (3-seed means, eval3 -> eval6): gains where it was aimed,
bridge_the_gap 0.33 -> 0.56, falling_down 0.29 -> 0.62, terraform 0.11 -> 0.29, sopwith_back 0.24 -> 0.52,
backspace_figadore 0.17 -> 0.42, super_section 0.67 -> 0.97; losses on lovely_drive 0.74 -> 0.50, captain_katamov
0.48 -> 0.26, reverse_ground_battle 0.54 -> 0.37, lazer_car 0.58 -> 0.46. hyperspace unchanged (0.15).
Verdict: keep it (it targets a real failure and the net is positive); confirm on the leaderboard when convenient.

## Code-policy agent v2 (eval8), 14 games, seed 1

| | norm | norm3 |
|---|---|---|
| eval3 public agent, seed 1 | 0.729 | 0.367 |
| eval3 public agent, 3-seed mean | 0.681 | |
| eval6 repeat breaker, 3-seed mean | 0.724 | |
| eval7 policy v1, seed 1 | 0.707 | |
| eval8 policy v2, seed 1 | 0.716 | 0.323 |

Mixed, not ahead. The policy is much better on some games and worse on others (norm3, eval8 vs eval3 seed 1):
roads 0.93 vs 0.48 (raw 2,291 vs 1,166), bridge_the_gap 0.22 vs 0.11, terraform 0.17 vs 0.08, lazer_car 0.26 vs 0.13;
but stay_off_the_line 0.62 vs 1.00, boing_kat 0.41 vs 1.00, pulse 0.23 vs 0.25, falling_down 0 vs 0.29.
THINK works: the hyperspace controller reasoned that the red GAME OVER text was being taken for an enemy, and its
logic uses the small dots now. Still 0 there.

Next idea: the two agents are complementary per game, and the competition plays each game for 10 minutes, long
enough to try both. Let each game run the policy and the plain agent in turns and keep whichever raises the score
faster (arbitration on the score the agent already reads every few seconds).
| eval9 | 7 | 28 Nov 2026 07:10 | done: arbitration, 24 games, seeds 1-3: **0.656 / 0.683 / 0.603, mean 0.647** vs eval6 0.711 (same seeds). Worse than the repeat breaker alone and than the public agent (0.667). 10,582 s, no model errors. |

## Arbitration (cell12c v3)

Within each game: a dedicated cheap model call reads the score every 4 s; the first minute alternates 15 s phases
plain, policy, plain, policy (the policy is written in the background during the plain phase); each controller's
score gain per second is summed (drops such as restarts count as 0); then the faster one plays, and the other gets
one 15 s phase every 2 minutes to re-check. No readable score: the plain agent (with the repeat breaker) plays.
Unit-checked with fake games: policy-favouring score -> policy chosen, plain-favouring -> plain, no score -> plain.

## eval9 verdict: arbitration loses (0.647 vs 0.711)

Per game, mean of seeds 1-3 (eval9 arbitration vs eval6 repeat breaker): falling_down 0.00 vs 0.62,
sopwith_back 0.07 vs 0.52, backspace_figadore 0.42 vs 0.42, captain_katamov 0.34 vs 0.26, bridge_the_gap 0.67 vs 0.56,
terraform 0.25 vs 0.29, lazer_car 0.52 vs 0.46, hyperspace 0.04 vs 0.15.
The policy ran 50-90% of the steps in most games, including games where it scores nothing (falling_down 78-83%,
hyperspace 49-87%, sopwith_back 53-86%). Two causes, both visible in the counts:
1. The trials cost half of a 2-minute game (4 x 15 s), and every switch drops the plain agent's context.
2. The score reader gives the policy credit for numbers that are not the score (distance, timers) or for noise, so the
   choice is close to a coin flip; with no score both rates are zero and the alternation keeps running.
Not submitted. run11 (repeat breaker only) stays the candidate.
| eval10 | 8 | 28 Nov 2026 15:40 | done: **0.636 / 0.671 / 0.713, mean 0.673** (vs eval6 0.711). Stall takeover (plain agent + repeat breaker plays; the code policy gets 25 s only after the score has been flat 30 s, keeps control while it raises the score, back-off doubles per failed try), 24 games, seeds 1-3; compare with eval6 0.711 |

## eval10 verdict: stall takeover also loses (0.673 vs 0.711)

Better than eval9 (0.647) but still below the repeat breaker alone. The policy still ran 40-70% of steps in most games:
on many games the score only moves at level ends, so 30 s without a rise is normal play, not being stuck.
Mean of 3 seeds, eval10 vs eval6: wins on terraform 0.52 vs 0.29, lazer_car 0.68 vs 0.46, captain_katamov 0.47 vs 0.26,
backspace_figadore 0.58 vs 0.42; losses on bridge_the_gap 0.22 vs 0.56, falling_down 0.21 vs 0.62.
Two evals in a row say the code policy does not pay overall. Not submitted.
