# Daniel Franzen (GGA public LB 0.588, 1st on 29 Nov 2026): what is public

His GGA code is not public, and he has no GGA discussion posts. Public: his ARC-AGI-3 Milestone 2 solution
(notebook dfranzen/arc-agi-3-milestone-2-solution, write-up kaggle.com/writeups/dfranzen/arc-agi-3-milestone-2,
repo github.com/da-fr/arc-agi-3-solution), built on Tufa Labs' Duck harness. The Qwen3.8-Flash-Next serving stack
every public GGA notebook uses (pennyroyal-v253, Intel W4A16, albucino drafter) is his. ARC-AGI-3 is turn-based, GGA is
real time, so this is his method, not his GGA agent.

Leaderboard 29 Nov 08:40: Franzen 0.588, Keith Tyser 0.477, Lebxgue. 0.441, Tufa Labs 0.401, then 0.400 and a big
cluster at 0.34-0.36 (all the public-notebook forks, us included).

## His ARC-AGI-3 recipe (from the write-up)
1. Duck core: the model plays through a Python tool (code inspects the board, tests mechanics, sends actions).
2. One growing conversation per game, model thinking kept (removing it was a large regression), 128k context,
   trimmed in big blocks (to ~57k) so the prefix stays cached: 93% of prompt tokens reused from cache.
3. Throughput is the lever: 10 parallel streams, MTP speculative decoding, his SGLang patches (Mamba checkpoint
   retention, prefetch). "Scores were still improving near the end of runs."
4. Perception: image scale 4x -> 10x was the biggest image gain; a difference image of changed pixels after each
   action; the fatal frame after a game over; animation frames as REPL variables (strongest perception gain).
5. Game-over prompt: diagnose the cause from the frame before death; never replay the sequence that just failed.
6. Level-up prompt: carry mechanics forward, inspect new elements, rebuild the plan for the new board.
7. Guards: stop a batch of actions once an action leaves the board unchanged.
8. Kept model-written Python functions across calls (no re-generation).
9. Did not help: structured world-model notes (turning them off was best), summaries, prescriptive verification.

## What our agent (0.339/0.360 public stack) does differently
- Stateless short prompts (~3k tokens) for the actor every 0.25-0.45 s and a coach every 15 s; no running
  conversation, no retained reasoning, no cache reuse beyond the static system prompt.
- One image per call; no difference image; no death frame; no explicit game-over diagnosis.
- Our code-policy attempt (eval7-10) was a thin version of the Duck idea: short context, 1,100-token replies,
  rewritten every 12 s.

## Candidates, cheapest first
A. Game-over handling: detect death/reset (big screen change + score drop or menu), give the coach the last frame
   before it and a diff image, and the instruction not to replay the failed sequence.
B. Difference image for the coach (changed pixels since its last call), as a second image.
C. Coach as one rolling conversation with retained thinking and block trimming, so it accumulates what it learned
   about the game instead of rebuilding from a 3k-token snapshot every 15 s.
