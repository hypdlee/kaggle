# Game Agent: Run 11 (public Qwen agent + repeat breaker), submitted 28 Nov 2026, public score 0.333

**Objective:** check on the leaderboard whether the repeat breaker's offline gain holds (eval6: 0.711 vs 0.667 over 3
seeds on 24 jam games, +0.044, about 1.7 standard errors).

**What changed vs run 10 (0.324):** cell 12 gets `ops = self._break_repeat(ops)` right after the act reply is parsed,
and cell 12b (`game-agent/eval_qwen/cell12b.py`) is inserted after it. Everything else is ozertuu's v8 unchanged.

**How to run:** import into the juniorak/gga-agent-0-339 notebook (it carries the Qwen inputs), Save & Run All,
check the log (model ready, "repeat breaker on", placeholder parquet written), then submit. Waiting for Ankit's go-ahead.

**Result:** _not submitted yet._

## Result

Public leaderboard 0.333 (run10, the same agent without the breaker: 0.324). Best submission so far.
