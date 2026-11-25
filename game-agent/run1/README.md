# Game Agent: Run 1

Entry for the Kaggle competition [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)
(GARC, sponsored by Princeton University).

## Objective

Build one offline agent that plays 32 real-time browser games it has never seen (platformers, shooters, puzzles,
racing and more). Each game runs for 10 minutes and does not pause while the agent thinks. The agent sees only screen
frames plus a short brief of the goal and controls, and acts with mouse and keyboard inputs every 200 ms.

- **Score per game:** 0 (no better than doing nothing) to 1 (matches the human baseline), capped at 1.
- **Public leaderboard:** mean over 16 games, including the 4 sample games.
- **Private leaderboard (decides the ranking):** mean over the other 16, all unseen games.
- **Limits:** notebook only, internet off, RTX Pro 6000 (96 GB), 15 min startup, 90 s per decision, 9 h total.
- **Deadline:** final submissions by 1 March 2027.

Because the private board contains none of the 4 sample games, the goal of this work is an agent that plays
**unseen** games well, not one tuned to the samples.

## What run 1 is

`gga_v2_run1.ipynb` is the notebook submitted on 25 Nov 2026. It is the host's Gemma 4 31B starter with two cells
replaced:

1. **Setup cell:** finds the competition data and the `gemma-4-31b-it-qat-w4a16-ct` weights wherever Kaggle mounts
   them, prints every attached input, and stops with exact fix steps if an input is missing or the wrong Gemma
   variation is attached. In the competition rerun it never stops; a rule-based fallback plays instead.
2. **Agent cell (`v2_hidden_game_cell.py`):** the v2 agent for unseen games.

### The v2 agent

Gemma 4 31B (4-bit weights unpacked to bf16, about 0.5 to 0.75 s per reply) reads the frame and brief and answers one
JSON action. A code layer around it handles the failures that cause zero scores on unseen games:

| Part | What it does |
| --- | --- |
| No artificial wait | Replies go out as soon as Gemma is done (the starter waited 1.25 s; removing the wait plus a start step took a public notebook from 0.093 to 0.138). |
| Start step | On a still screen matching the game's opening screen, plays the start inputs named in the brief ("Click Play", "press R to restart"), then Space/Enter and clicks down the centre. Gives up after 6 s per screen and 24 s per game; quick successful starts cost nothing. |
| Change detection | A fine 160x100 grid, so a one-tile move in a turn-based game counts as progress and only a truly dead screen counts as frozen. |
| Feedback in the prompt | The last few actions with what each did on screen, refusal reasons from the game, and how long the screen has been still. |
| Frozen-screen breaker | After 8 s with no change, code injects a different input: 6 quick probes (restart inputs first), then one every 10 s so slow puzzles are not flooded. |
| `clicks` macro | Up to 15 fast clicks in one reply for clicker games; switches itself off if the game refuses it twice. |
| Safety | Any error plays `skip`; Gemma failing 10 times in a row hands over to a rule-based player driven by the brief. |

## How it was built and checked

1. Read the competition pages, the host's starters and the leading public notebooks to fix the exact harness API and
   what had already been measured on the board.
2. Wrote the agent and tested it against a mock harness (`tests/`): start step, leaving menus, frozen screens with
   back-off, turn-based games, new-game reset, reply parsing, the macro, Gemma failures, bad observations and timing
   (about 1.5 ms per step for the code layer).
3. Ran it on Kaggle. A clean run loaded Gemma in 47 s and played all 4 sample games with 0 refused actions.
4. Fixed the issues the Kaggle runs exposed: missing inputs, the wrong Gemma variation attached, and the demo cell
   reading `agent.last_action`, which stopped Save & Run All before `submission.parquet` was written.

Run the tests with `python tests/test_v2.py` (needs numpy and pillow).

## How to read the run 1 score

Run 1 has no sample-game solvers, so its score measures the agent on its own. Reference points on the public board:
host starter 0.093, start step plus no wait 0.138.

| Score | Meaning | Next step |
| --- | --- | --- |
| 0.14 or higher | v2 beats the best published Gemma agent | Put v2 into a copy of the public "GGA Public Solver" notebook (scripted sample-game solvers plus Gemma) |
| 0.09 to 0.14 | Better than the starter, but a v2 feature costs points | Switch features off one at a time |
| Under 0.09 | Something misfires (likely the start step or breaker on gameplay) | Read the submission log |

**Result (25 Nov 2026): public score 0.134.**

This ties the start step plus no wait notebook (0.138, and 0.145 when its author reran it) within run-to-run noise.
So v2 keeps the known gain over the starter (0.093), but its extra features (fine change detection, prompt feedback,
frozen-screen breaker, `clicks` macro) show no measurable gain on the public board. The public score mixes the 4
sample games with 12 unseen ones, so this cannot yet say whether v2 is better or worse on unseen games alone.

## Files

| File | What it is |
| --- | --- |
| `gga_v2_run1.ipynb` | The submitted Kaggle notebook |
| `v2_hidden_game_cell.py` | The agent cell on its own, to paste into other notebooks |
| `tests/test_v2.py` | Mock-harness tests for the agent |
| `tests/mock/gga/` | Minimal stand-in for the harness's `gga.protocol` |

Kaggle inputs: the competition data, and Models > Gemma 4 > Other > `gemma-4-31b-it-qat-w4a16-ct` > V2.
Accelerator RTX Pro 6000, internet off.
