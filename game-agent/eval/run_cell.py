# ===================== 5. Score agent variants on the jam games =====================
# Each variant is the same agent file with different settings (passed through the environment). Every game runs
# 2 min of game time in its own process; Gemma answers from the server above, one request at a time.
# Results are saved after every variant to /kaggle/working/eval_results.csv, so a stopped run keeps what finished.
import json, os, subprocess, sys, time
import pandas as pd

# ---- what to run ----
GAME_SETS = {
    # eval1: 12 non-trivial scored games, about 2 per genre
    'quick': ['roads', 'lazer_car', 'radius_raid', 'junojs', 'pulse', 'far_from_ground_control',
              'falling_down', 'boing_kat', 'stay_off_the_line', 'hyperspace', 'terraform', 'cat_out'],
}
# These scored 1.00 for every variant in eval1 (the reference player is weak), so they cannot tell variants apart.
SATURATED = {'roads', 'radius_raid', 'pulse', 'stay_off_the_line', 'cat_out'}
GAME_SET = 'hard'                  # 'quick' (eval1's 12), 'all' (every non-trivial scored game), 'hard' (all minus SATURATED)
MINUTES = 2.0                      # game time per game (the competition plays 10)
TIME_BUDGET_H = 8.3                # stop starting new variants after this much notebook time (the limit is 9 h)
VARIANTS = {                       # name -> settings for the agent (see cell 2c of the submission notebook)
    'v2': 'V3_ENABLE=0',
    'v2_rep': 'V3_ENABLE=0',                               # identical rerun: measures run-to-run noise
    'v2_img512': 'V3_ENABLE=0,IMAGE_SIDE=512',             # smaller frame: faster Gemma replies?
    'v2_noquiet': 'V3_ENABLE=0,QUIET_HINT_S=99999.0',      # the "screen is quiet" hint never fires
}

meta = json.loads((WORK / 'data/extra_games/games_extra.json').read_text())['games']
scored = [g for g, v in meta.items() if v.get('scoring') and not v.get('trivial') and g != 'off_line']
if GAME_SET == 'all':
    run_games = scored
elif GAME_SET == 'hard':
    run_games = [g for g in scored if g not in SATURATED]
else:
    run_games = [g for g in GAME_SETS[GAME_SET] if g in meta]
print(f'{len(run_games)} games x {len(VARIANTS)} variants, {MINUTES} min each:', ', '.join(run_games))


def norm(game, raw):
    sc = meta[game].get('scoring') or {}
    if raw is None or not sc or sc['reference'] <= sc['idle']:
        return None
    return min(1.0, max(0.0, (float(raw) - sc['idle']) / (sc['reference'] - sc['idle'])))


def run_variant(name, flags):
    env = dict(os.environ, GGA_FLAGS=flags, GGA_AGENT_DIR='/tmp/gga_agents', GGA_GEMMA_PORT=str(GEMMA_PORT))
    before = dict(SERVER_STATS)
    t0 = time.time()
    cmd = [sys.executable, '-u', 'tools/extra_games_score.py', '--agent', '/tmp/gga_agents/agent_remote.py',
           '--jobs', '1', '--games', ','.join(run_games), '--minutes', str(MINUTES), '--tag', name]
    out = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True)
    print(out.stdout[-3000:])
    if out.returncode:
        print('stderr:', out.stderr[-2000:])
    calls = SERVER_STATS['requests'] - before['requests']
    secs = SERVER_STATS['seconds'] - before['seconds']
    print(f'{name}: {time.time() - t0:.0f} s, exit {out.returncode}, Gemma calls {calls}, '
          f'mean Gemma time {secs / max(calls, 1):.2f} s, server errors {SERVER_STATS["errors"] - before["errors"]}')
    rows = []
    for g in run_games:
        p = WORK / 'logs/extra_games/runs' / name / f'{g}.json'
        rec = json.loads(p.read_text()) if p.exists() else {}
        r = rec.get('reading') or {}
        raw_value = r.get('best_value', r.get('value'))
        rows.append(dict(variant=name, game=g, genre=meta[g]['genre'], raw=raw_value, norm=norm(g, raw_value),
                         status=rec.get('status', 'missing')))
    return rows


results = []
for name, flags in VARIANTS.items():
    if (time.time() - T0) / 3600 > TIME_BUDGET_H:
        print(f'Time budget reached: {name} and later variants not run.')
        break
    results += run_variant(name, flags)
    pd.DataFrame(results).to_csv('/kaggle/working/eval_results.csv', index=False)
