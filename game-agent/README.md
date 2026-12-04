# Generalist Gaming Agent: Experiment Findings

**Last verified: 4 December 2026.** The best public score on this account is
**0.339 (Run15)**. Run22 scored 0.338 and is a useful comparison baseline.
No experiment has yet demonstrated a reliable improvement over Run15.

The [competition](https://www.kaggle.com/competitions/generalist-gaming-agent/overview)
evaluates one offline agent across 32 games. Four practice games are available
locally; the public and private leaderboards each use 16 games. The agent must
generalize beyond the games available for development. Public scores are
leaderboard scores, not percentages of games won; they do not guarantee the
same ranking on the private leaderboard.

For the historical experiment log and offline measurements, see
[RESULTS.md](RESULTS.md). The experiment queue is in [QUEUE.md](QUEUE.md).
The table below reports the public scores observed on this account.

## Results at a glance

| Run | Change or comparison | Public score | Current interpretation |
| --- | --- | ---: | --- |
| 15 | Established Qwen-based public agent, unchanged | **0.339** | Best verified account submission; preserve it. |
| 22 | Run21 with actor pacing floor reduced from 0.25 s to 0.20 s | **0.338** | Promising comparison baseline; a causal gain is not established. |
| 11 | Run10 plus repeat breaker | 0.333 | Above Run10's 0.324; one comparison is not conclusive. |
| 12 | Another public Qwen stack, unchanged | 0.332 | Competitive, but below Run15 on this account. |
| 24 | Run22 plus bounded planner-memory ablation | 0.331 | Below Run22 by 0.007; no gain demonstrated. |
| 21 | Run20 with score-based replay disabled, 0.25 s pacing | 0.326 | Control for the replay and pacing experiments. |
| 10 | Public Qwen agent, unchanged | 0.324 | Baseline for Run11. |
| 23 | Run21 plus numeric-key parser fix, 0.25 s pacing | 0.320 | Parser fix works in focused tests; score benefit is unknown. |
| 9 | Earlier agent with 512 px images | 0.319 | Offline gains did not carry over clearly to the public score. |
| 14 | Planner extras on the earlier Qwen stack | 0.317 | Offline gain did not translate to a public score gain. |
| 20 | Run15-based agent plus score-based replay | 0.315 | Lower score; cause cannot be established from one run. |
| 16-19 | Generated controllers, reflexes and hand-back variants | 0.293-0.314 | These implementations scored below the stronger baselines. |

These are separate submissions. A difference in score is an observation, not
proof that a code change caused it. See [RESULTS.md](RESULTS.md) for all runs
and their precise comparisons.

## 1. The existing agent is the safest foundation

Run15 copied an established public Qwen-based notebook and scored 0.339 on this
account. Its architecture uses a fast actor, a background planner and scripted
solvers for the supplied practice games. Other games use the general agent.
Run22, a separate pacing experiment, scored 0.338.

The observed results justify preserving Run15 and using Run22 as a controlled
fast-pacing baseline. They do not prove that either version is universally
better across games or will rank higher on the private leaderboard.

## 2. Response speed is promising, not yet proven

Run21 and Run22 differ in the actor pacing setting:

| Comparison | Actor pacing floor | Score |
| --- | ---: | ---: |
| Run21 | 0.25 s | 0.326 |
| Run22 | 0.20 s | 0.338 |

Run22 scored 0.012 higher. Fast games can be sensitive to delayed actions, so
the result is worth investigating. The setting is a minimum wall-time floor:
it does not guarantee every decision finishes within that interval, because
inference and other work can take longer. Each variant has only one reported
score; run-to-run variation may contribute to the difference.

**Next test:** repeat controlled baseline and pacing comparisons when the
submission budget permits. Measure real end-to-end response latency separately
from the configured pacing floor.

## 3. Numeric-key parsing is fixed, but its game impact is unclear

The original command parser treated standalone numbers as counts or durations
and could emit no action for valid inputs such as `tap 1`, `tap 2 3` and
`hold 1 500`. Run23 interprets an initial single digit as the key for the
relevant commands, with following numbers retaining their count or duration
role. Focused local tests passed for the fix.

Run23 scored 0.320 versus Run21's 0.326. That does not establish that the fix
hurt: the hidden games' use of numeric keys and the effect of run variation
are unknown. Run23 used 0.25 s pacing, whereas Run22 used 0.20 s pacing; a
Run23-versus-Run22 comparison changes both pacing and parsing.

**Next test:** add only the numeric-key fix to Run22, compare with unchanged
Run22, and repeat as resources permit.

## 4. Planner memory did not demonstrate an improvement

Run24 extended Run22 with bounded memory of older completed actions and
screen changes, plus a small set of model-generated `LEARNED` statements
labeled as unverified hypotheses. Memory is reset at game boundaries. The
planner is explicitly told that screen change is neither reward nor proof of
causation. Run24 kept Run22's 0.20 s pacing and excluded Run23's numeric-key
fix to keep the memory comparison separate.

The initial GPU notebook run succeeded and the competition rerun scored
**0.331**, compared with **0.338** for Run22. Focused tests covered memory
behavior and mocked planner/actor lifecycle paths; they did not demonstrate
gameplay improvement. A CPU-only prompt-construction microbenchmark also
measured a longer example prompt, but did not measure tokenization, model
inference or end-to-end game latency.

Possible explanations for the score difference include unhelpful memories,
extra prompt processing and run-to-run variation. There is no evidence here
that isolates the cause. Keep memory as an experiment, not the default.

The broader blueprint's trained temporal encoder, decision transformer, world
model, curiosity reward and online LoRA are **not implemented** by Run24.

## 5. Score-based replay lacks reliable reward attribution

Run20 added a heuristic that associates actions with changes in an apparent
score region and may replay them. It scored 0.315; Run15 scored 0.339 and
Run21, which disabled replay, scored 0.326.

A changing screen region might be a timer, animation or another interface
element. Even a genuine score change after an action is not proof that the
action caused it. The comparison does not isolate a causal loss, but it does
not justify enabling this heuristic by default.

**Requirement before retrying:** validate both reward detection and attribution
to an action in a comparable state, rather than treating pixel change as score.

## 6. Generated controllers and reflexes underperformed

Runs16-19 tried model-written controllers, reflexes and a hand-back variant.
Their public scores were 0.301, 0.314, 0.311 and 0.293 respectively. All were
below the stronger baseline results.

Local evaluation showed that a generated controller could take over many
steps even when it played badly. These designs also changed how concurrent
model requests were used, which could affect response timing. The public
scores do not isolate either factor.

**Lesson:** a controller needs evidence that it is helping, a measurable
failure signal and a reliable hand-back path. Do not replace the tuned actor
across most of a game with an unvalidated controller.

## 7. Offline improvements have not reliably predicted leaderboard gains

Run9's 512 px image setting and Run14's planner additions showed promising
offline results, but their public scores were 0.319 and 0.317 respectively.
Local jam games are not the hidden leaderboard games, so a change can improve
the local sample without generalizing.

Use offline tests to catch regressions, measure latency, compare behavior and
investigate failures. Treat their scores as screening evidence rather than
proof that a submission will improve.

## 8. Close scores require repeated, controlled comparisons

Two early submissions of an unchanged notebook scored 0.320 and 0.321. Those
two observations do not establish that variation is always 0.001. Timing,
game behavior and evaluation conditions can make close comparisons difficult.
In particular, one 0.338 result and one 0.331 result cannot establish the
causal effect of Run24's memory change.

For future experiments:

1. Preserve Run15 and choose a named baseline.
2. Change one policy or runtime setting at a time.
3. Keep inputs and configuration consistent; record version and status.
4. Repeat baseline and candidate when the submission budget permits.
5. Record public scores, test conditions and any available game-level evidence.
6. Distinguish successful notebook execution from the separate competition
   rerun and its eventual score.

## 9. Local GPU tests measure feasibility, not game quality

Local tests showed that a compact vision-model pipeline could process
gameplay frames within a short interval, but the tested model had random
weights. Its predictions were not evidence of game understanding or a higher
score. Local hardware also does not replicate the larger Kaggle Qwen serving
setup.

A small pixel-difference calculation was faster on CPU than on CUDA when
transfer and synchronization were included. Use GPU acceleration where the
workload and end-to-end measurements justify it, not automatically for every
small image operation.

## Current priorities

1. Preserve Run15 as the best verified checkpoint.
2. Use Run22 as the fast-pacing baseline for isolated changes.
3. Test Run22 plus the numeric-key fix, with repeated comparisons if practical.
4. Investigate memory and controllers only with measurable effectiveness,
   failure detection and reliable hand-back.
5. Check free compute availability before accelerator runs; do not assume
   a different accelerator is a drop-in replacement or bypasses quota limits.

Keep the [results log](RESULTS.md) current as scores arrive. No future
monitoring or submission is implied by this document.
