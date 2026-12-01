# How others solved real-time game agents (research, 1 Dec 2026)

## The two closest papers (both Nov 2026, both real-time browser/arcade games from pixels)

**AutoPILOT** (arXiv 2611.28202, UIUC): the model chooses per situation between one primitive action, an open-loop
macro, and a closed-loop Python controller `run(api)` that keeps playing until a *wake event*: the controller hands
off (with a reason), returns, a macro finishes, a decision screen appears, the scene changes (half the screen differs
from 1 s earlier and holds), or 120 s pass. After failures the model reflects at the next wake and revises.
Real time with GPT-6.1 Sol: 68.6% vs 38.3% for the act-every-call baseline (VISTA); hostile real-time games
62.5% vs 16.7%. Ablation: no controller 64.7%, no controller and no macro 45.8%.

**ViCoR, visual conditioned reflexes** (arXiv 2611.18723): the slow model registers *reflexes*: reference crops of
objects, a search region, and a Python guide function that only decides WHEN to act (e.g. time-to-contact
= distance / closing speed) and passes a short instruction. A CPU detector tracks the objects every frame; when the
guide fires, the same model in no-thinking mode looks at a motion-annotated crop (trail + time-to-contact) and picks
the action or NONE. The reflex library is checkpointed whenever the score improves (`restore_best`).
Results: ViCoR 42.7% vs main-model-only 31.9% vs **blind Python rules 20.8%** (4 real-time games); motion-annotated
crops 42.7% vs static crop 30.1%.

## What this says about our runs
- run16/run17 were "blind Python rules" with weaker code from a 6B-active model: 0.301 / 0.314 vs 0.317-0.339 for
  the act-every-call agent. ViCoR measured the same ordering: blind rules < model every step < model + reflexes.
- What works in both papers: code decides *when* (and keeps playing between model calls), the model still decides
  *what* from a focused view; control returns to the model on defined events; the best version is kept and restored.

## Plan (replaces the always-on controller)
1. Reflexes, ViCoR style: the analyst writes `when(s)` guards (time-to-contact, object enters region, bar length) that
   wake our fast no-thinking actor with a one-line instruction and a motion-annotated crop around the player and target.
   Between triggers the actor plays as in the 0.360 agent.
2. Keep-best: a controller or reflex set stays only while the score rises faster than under the plain actor; on no
   progress for ~30 s or a death loop it is rolled back to the best one (or none).
3. Wake events (AutoPILOT): scene change, death, decision screen, controller handoff go to the analyst at once.
