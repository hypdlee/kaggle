# ===================== E4. Score agent variants on the jam games =====================
# Each variant is the same agent file with different settings. GGA_JITTER_SEED gives every game a seeded random
# 0-1 s wait at the start, so two runs of the same agent take different paths, the way any real change does. Repeats
# with different seeds therefore measure the real noise, which exact reruns hide (greedy decoding replays itself).
import json, os, subprocess, sys, time
import pandas as pd

MINUTES = 2.0                      # game time per game (the competition plays 10)
TIME_BUDGET_H = 8.0                # stop starting new variants after this much notebook time
VARIANTS = {                       # name -> (GGA_FLAGS, GGA_JITTER_SEED); same seeds as eval3 (qwen_s1..s3)
    'stall_s1': ('REPEAT_FIX=1,POLICY_ENABLE=1,ARB_ENABLE=1,STALL_S=30', '1'),
    'stall_s2': ('REPEAT_FIX=1,POLICY_ENABLE=1,ARB_ENABLE=1,STALL_S=30', '2'),
    'stall_s3': ('REPEAT_FIX=1,POLICY_ENABLE=1,ARB_ENABLE=1,STALL_S=30', '3'),
}
# Optional: only the games the agent fails in most seeds of eval3; None = every non-trivial scored game
ONLY_GAMES = None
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
    env = dict(EVAL_ENV, GGA_FLAGS=flags, GGA_JITTER_SEED=seed, GGA_CALL_LOG=log,
               GGA_TRACE_DIR=f'/kaggle/working/traces/{name}')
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

# ---- per-game digest of the traces: what the agent did and what the model said ----
from collections import Counter


def digest(name):
    files = sorted(Path(f'/kaggle/working/traces/{name}').glob('*.jsonl'))
    print(f'\n######## traces for {name}: {len(files)} files for {len(run_games)} games (in play order)')
    for game, f in zip(run_games, files):
        recs = [json.loads(line) for line in open(f) if line.strip()]
        brief = next((r for r in recs if r['k'] == 'brief'), {})
        steps = [r for r in recs if r['k'] == 'step']
        models = [r for r in recs if r['k'] == 'model']
        row = next((r for r in results if r['variant'] == name and r['game'] == game), {})
        print(f'\n=== {game} | raw {row.get("raw")} norm {row.get("norm")} | {len(steps)} steps, {len(models)} model calls')
        print('brief:', brief.get('desc', '')[:220], '| controls:', brief.get('controls', '')[:150])
        print('tools:', dict(Counter(r['tool'] for r in steps)), '| step modes:', dict(Counter(r.get('m', '') for r in steps)),
              '| controller:', dict(Counter(r.get('c', '') for r in steps)))
        refused = [r for r in steps if r.get('ok') is False]
        if refused:
            print(f'refused {len(refused)}:', dict(Counter(r.get('err', '')[:60] for r in refused).most_common(4)))
        print('top inputs:', [f'{n}x {p[:60]}' for p, n in Counter(f"{r['tool']} {r['p']}" for r in steps
                                                                        if r['tool'] != 'skip').most_common(6)])
        print('model modes:', dict(Counter(r.get('mode', '') for r in models)),
              'mean s', round(sum(r['s'] for r in models) / max(len(models), 1), 2))
        for r in [m for m in models if m.get('mode') == 'plan'][:1]:
            print('  plan:', r['out'][:200].replace('\n', ' / '))
        pols = [m for m in models if m.get('mode') == 'policy']
        print(f'  policies written: {len(pols)}, mean {sum(m["s"] for m in pols) / max(len(pols), 1):.1f} s each')
        for tag, r in (('first', pols[0]), ('last', pols[-1])) if len(pols) > 1 else (('only', pols[0]),) if pols else ():
            print(f'  policy ({tag}):', r['out'][:700].replace('\n', ' / '))
        for r in [m for m in models if m.get('mode') == 'line'][:5]:
            print('  act :', r['out'][:160])
        for r in [m for m in models if m.get('mode') == 'line'][-3:]:
            print('  act (late):', r['out'][:160])


for name in VARIANTS:
    if any(r['variant'] == name for r in results):
        digest(name)
