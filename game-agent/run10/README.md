# Game Agent: Run 10 (new base: the public Qwen3.8-Flash-Next agent)

**Objective:** move to the strongest public approach and confirm its score on our account, as the base for further
work. Our Gemma 4 31B agent has sat at 0.311 to 0.321 across runs 2 to 9 whatever we changed.

**What it is:** an unchanged fork (Kaggle notebook **juniorak/gga-agent-0-339**, Version 1) of the public notebook
"GGA Agent 0.339+" by Ertugrul Ozer (ozertuu, Version 8: public 0.330, best 0.339). Its lineage per its own credits:
the general agent is "GGA: QwenFN agent" by nihilisticneuralnet, which serves Qwen3.8-Flash-Next with the stack from
dfranzen's ARC-AGI-3 milestone-2 solution (built on Tufa Labs' Duck harness); the scripted sample-game solvers are
Tong Hui Kang's, embedded in the notebook.

How it differs from our Gemma agent:
- **Model:** Qwen3.8-Flash-Next, a 125B mixture-of-experts with about 6B active parameters per token, 4-bit
  (Intel AutoRound), served by SGLang (Pennyroyal fork) with an MTP speculative drafter: much faster replies.
- **Action programs:** the model writes short command lines chained with `;` (click, clicks, move, drag, tap, hold,
  wait, type, plus macros such as aim_motion, strafe_fire, grid_cycle) instead of one JSON action.
- **Background coach:** a slower planning call runs in a thread pool and feeds a plan to the fast actor, so planning
  never blocks play.
- **CPU motion telemetry:** moving-blob centroids and velocities computed locally each step and given to the model.
- **Genre priors:** a keyword classifier on the brief adds a short tactic for tower defense, incremental, grid
  puzzle, card, rhythm, racing, physics and shooter games.
- **Start step:** code clicks through title screens, retiring an unverified opening screen after 6 s.

Inputs: competition data; dfranzen/pennyroyal-v253 (SGLang wheelhouse); dfranzen/intel-qwen3.8-flash-next-w4a16-
autoround; dfranzen/albucino-qwen3-8-flash-next-drafter; google/gemma-4 (attached, not used); notebook
ozertuu/gga-sglang-cache-builder. Accelerator RTX Pro 6000.

Log check before submitting: model ready at 751 s (weight precaching of 185 GB took 672 s), agent loaded, placeholder
parquet written. Note: the server must be ready by 13 min into the rerun or the agent plays cheap scripted probes until
it is; 751 s leaves under 30 s of margin.

**Result:** 0.324 public. Level with our Gemma agent (runs 2/5/9: 0.320, 0.321, 0.319) and below the public
notebook's own versions (0.330 to 0.339). Same conclusion as offline eval3 (Qwen 0.583 vs Gemma 0.594 on the hard
jam games): the faster model alone is not a step change, and the 0.330 to 0.339 public range is mostly run-to-run
noise, plus possibly model start-up time (404 to 1,599 s in our evals; the competition starts playing at 13 min).
