# ===================== 3b. v3 smoke test (skipped in the competition rerun) =====================
# Plays the v3 Gemma agent itself (not the scripted solvers) on each sample game, so this version's log shows
# whether each v3 layer works on real games: the genre and arms it picked, the keys the probe found live, where it
# thinks the player is, whether Gemma could read the score, and reply times. Set RUN_V3_SMOKE = False to skip.
import os
from statistics import median

RUN_V3_SMOKE = True
V3_SMOKE_SECONDS = 45

if RUN_V3_SMOKE and not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    from gga.game import Game
    v3_class = Agent._base if getattr(Agent, '_is_router', False) else Agent
    for name in ['asteroid_capitalist', 'blarglike', 'cavebots', 'off_line']:
        try:
            smoke = v3_class()                              # a fresh agent per game, like a new game in the run
            game = Game(name)
            game.initialize({'minutes': V3_SMOKE_SECONDS / 60})
            tools = game.tools()
            latency, refused = [], []
            while not game.is_terminal():
                obs = game.get_observation()
                action = smoke.step(obs, tools)
                result = game.handle_tool(action.tool, action.params)
                latency.append(smoke.thought_s)
                if not result.get('ok', True) and not game.is_terminal():
                    refused.append(result.get('error'))
            game.stop()
            used = {k: v for k, v in smoke.stats.items() if v}
            print(f'{name}: genre={getattr(smoke, "genre", "?")} arms={getattr(smoke, "arms", "?")} '
                  f'live_keys={getattr(smoke, "live_keys", None)} player_at={getattr(smoke, "avatar", None)} '
                  f'score={getattr(smoke, "score", None)} best={getattr(smoke, "best_score", None)} '
                  f'readable={getattr(smoke, "score_readable", None)}\n'
                  f'    reply median {median(latency):.2f} s, max {max(latency):.2f} s | refused {len(refused)} '
                  f'{refused[:2]} | layers {used}', flush=True)
        except Exception as exc:
            print(f'{name}: v3 smoke test failed ({type(exc).__name__}: {exc})', flush=True)
else:
    print('v3 smoke test skipped.')
