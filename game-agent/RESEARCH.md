# What the leaders do (research notes, 28 Nov 2026)

Leaderboard on 27 Nov: 1 Keith Tyser 0.477, 2 Daniel Franzen 0.475, 3 Dries @ Tufa Labs 0.401, 4 0.381; then a large
cluster at 0.338 to 0.345 (forks of the public "GGA Agent 0.339+"). Us: 0.324 (Qwen fork), 0.321 (Gemma).

## Evidence that our current family has hit its ceiling
- Gemma 4 31B agent and Qwen3.8-Flash-Next agent are level offline (hard jam games 0.594 vs 0.583) and on the
  leaderboard (0.321 vs 0.324). Settings changes (512 px, hints, probe, v3 layers) never beat noise.
- Traces (eval5): failures are open-loop timing (bridge hold length, lane switching, steering) and loops. A model that
  answers every 0.6 s and emits fixed timed programs cannot play reaction games closed-loop.

## The ARC-AGI-3 lineage of the top teams
- Tufa Labs (#3 here) won ARC-AGI-3 milestone 1 with "The Duck": the model plays by writing and running Python in a live
  REPL. Game state is exposed as Python variables, helpers (segmentation into connected components), actions are
  functions it can call in loops; context is kept bounded by evicting old turns; a carried "world model" note.
  Write-up: kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133; code: github.com/Tufalabs/duck-harness
  (MIT). Their finding: hand-crafted tools hurt, gains came from better base models and multimodality.
- Daniel Franzen (#2 here) built the Qwen3.8-Flash-Next serving stack the public GGA notebooks reuse (from his ARC-AGI-3
  milestone-2 solution).
- Earlier ARC-AGI-3 winners: StochasticGoose (Tufa, RL with CNNs), graph-based exploration of state-action pairs.

## Hypothesis for GGA
Real-time games need a controller that reacts every step, not a model that answers every 0.6 s. The Duck's idea,
adapted: the model writes a Python **policy** (a function of the current frame, objects and motion) that runs every
200 ms step on CPU with no model latency, and the model keeps rewriting it in the background from what it observes
(score, deaths, what moved). The model does what coding models are good at (write and fix code) instead of what they
are slow at (react).
