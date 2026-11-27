# ===================== E4. Score agent variants on the jam games =====================
# Each variant is the same agent file with different settings. GGA_JITTER_SEED gives every game a seeded random
# 0-1 s wait at the start, so two runs of the same agent take different paths, the way any real change does. Repeats
# with different seeds therefore measure the real noise, which exact reruns hide (greedy decoding replays itself).
import json, os, subprocess, sys, time
import pandas as pd

MINUTES = 2.0                      # game time per game (the competition plays 10)
TIME_BUDGET_H = 8.0                # stop starting new variants after this much notebook time
VARIANTS = {                       # name -> (GGA_FLAGS, GGA_JITTER_SEED)
    'qwen_s1': ('', '1'),
}
# eval4 (diagnostic): only the games the agent fails in most seeds of eval3; None = every non-trivial scored game
ONLY_GAMES = ['bridge_the_gap', 'hyperspace', 'terraform', 'backspace_figadore', 'sopwith_back', 'glitched_15',
              'falling_down', 'super_section']
meta = json.loads((WORK / 'data/extra_games/games_extra.json').read_text())['games']
run_games = [g for g, v in meta.items() if v.get('scoring') and not v.get('trivial') and g != 'off_line']
if ONLY_GAMES:
    run_games = [g for g in ONLY_GAMES if g in run_games]
print(f'{len(run_games)} games x {len(VARIANTS)} variants, {MINUTES} min each:', ', '.join(run_games))


def norm(game, raw, cap):
    sc = meta[game].get('scoring') or {}
    if raw is None or not sc or sc['reference'] <= sc['idle']:
        return None
    return min(cap, max(0.0, (float(raw) - sc['idle']) / (sc['reference'] - sc['idle']))) / cap


def run_variant(name, flags, seed):
    log = f'/tmp/gga_qwen/calls_{name}.txt'
    if os.path.exists(log):
        os.remove(log)
    env = dict(EVAL_ENV, GGA_FLAGS=flags, GGA_JITTER_SEED=seed, GGA_CALL_LOG=log)
    t0 = time.time()
    cmd = [sys.executable, '-u', 'tools/extra_games_score.py', '--agent', '/tmp/gga_qwen/agent_qwen_remote.py',
           '--jobs', '1', '--games', ','.join(run_games), '--minutes', str(MINUTES), '--tag', name]
    out = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True)
    print(out.stdout[-3500:])
    if out.returncode:
        print('stderr:', out.stderr[-2000:])
    calls, errs, mean_s = read_calls(log)
    print(f'{name}: {time.time() - t0:.0f} s, exit {out.returncode}, model calls {calls} (errors {errs}), '
          f'mean model time {mean_s:.2f} s')
    rows = []
    for g in run_games:
        p = WORK / 'logs/extra_games/runs' / name / f'{g}.json'
        rec = json.loads(p.read_text()) if p.exists() else {}
        r = rec.get('reading') or {}
        raw_value = r.get('best_value', r.get('value'))
        rows.append(dict(variant=name, game=g, genre=meta[g]['genre'], raw=raw_value, norm=norm(g, raw_value, 1.0),
                         norm3=norm(g, raw_value, 3.0), status=rec.get('status', 'missing')))
    return rows


results = []
for name, (flags, seed) in VARIANTS.items():
    if (time.time() - NOTEBOOK_START_TIME) / 3600 > TIME_BUDGET_H:
        print(f'Time budget reached: {name} and later variants not run.')
        break
    results += run_variant(name, flags, seed)
    pd.DataFrame(results).to_csv('/kaggle/working/eval_results.csv', index=False)

# Keep every game's log (and anything else the scoring script wrote) for reading after the run.
import shutil, tarfile
with tarfile.open('/kaggle/working/game_logs.tar.gz', 'w:gz') as tar:
    tar.add(WORK / 'logs', arcname='logs')
print('Saved /kaggle/working/game_logs.tar.gz', round(os.path.getsize('/kaggle/working/game_logs.tar.gz') / 1e6, 1), 'MB')
