"""Santa 2026 auto-submitter for Windows (also works on Linux).

Every cycle it:
  1. downloads new versions of public Kaggle datasets and notebook outputs for the competition,
  2. merges every program it has, puzzle by puzzle, keeping the shortest valid one (santa.py merge),
  3. checks the result with BOTH validators (santa.py validate and verify2.py),
  4. submits only if the score is strictly lower than your best score on Kaggle and lower than
     anything it already submitted,
  5. writes everything to WORK\\auto.log (and, with --git, commits the log to your repo).

Any CSV you drop into WORK\\sources (for example output of your own solver) is merged too.

Usage (PowerShell):
  python -W ignore auto_win.py --work C:\\santa_work --once --dry-run   # test, never submits
  python -W ignore auto_win.py --work C:\\santa_work --loop             # every 60 minutes, forever
"""
import argparse, csv, datetime, glob, io, json, os, re, shutil, subprocess, sys, sysconfig, time

HERE = os.path.dirname(os.path.abspath(__file__))
COMP = 'santa-2026'
FIXED = ['asteriospanoras/santa-2026-elf-programs-and-experiments']
QUERIES = ['santa 2026', 'santa-2026', 'elf calculator']
KSORTS = ['scoreAscending', 'dateRun']


def log(work, *a):
    line = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(line, flush=True)
    with open(os.path.join(work, 'auto.log'), 'a', encoding='utf-8') as f: f.write(line + '\n')


def kaggle_exe():
    exe = shutil.which('kaggle')
    if exe: return [exe]
    for scheme in ('nt_user', 'posix_user', None):
        try: d = sysconfig.get_path('scripts', scheme) if scheme else sysconfig.get_path('scripts')
        except KeyError: continue
        for name in ('kaggle.exe', 'kaggle'):
            p = os.path.join(d, name)
            if os.path.exists(p): return [p]
    sys.exit('Kaggle CLI not found. Run: pip install kaggle six   and then: kaggle auth login')


KG = None


def sh(cmd, timeout=900):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding='utf-8', errors='replace')
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired: return 124, '', 'timeout'
    except FileNotFoundError as e: return 127, '', str(e)


def rows(text, key):
    i = text.find(key)
    if i < 0: return []
    text = text[text.rfind('\n', 0, i) + 1:]
    return list(csv.DictReader(io.StringIO(text)))


def col(r, *names):
    low = {k.lower().replace('_', ''): v for k, v in r.items() if k}
    for n in names:
        v = low.get(n.lower().replace('_', ''))
        if v not in (None, ''): return v
    return None


def copy_csvs(work, folder, tag):
    n = 0
    for f in glob.glob(os.path.join(folder, '**', '*.csv'), recursive=True):
        if os.path.getsize(f) < 100_000 or os.path.basename(f).lower() in ('puzzles.csv', 'sample_submission.csv'): continue
        n += 1; shutil.copy(f, os.path.join(work, 'sources', f'{tag}_{n}.csv'))
    return n


def fetch(work, state):
    dl = os.path.join(work, 'dl'); os.makedirs(dl, exist_ok=True)
    refs = {r: None for r in FIXED}
    for q in QUERIES:
        rc, out, err = sh(KG + ['datasets', 'list', '-s', q, '--sort-by', 'updated', '--csv'], 120)
        if rc: log(work, 'dataset list failed:', (err or out).strip()[:200]); continue
        for r in rows(out, 'ref'):
            ref = col(r, 'ref')
            if ref and ('santa' in ref.lower() or 'elf' in ref.lower()): refs[ref] = col(r, 'lastUpdated')
    got = 0
    for ref, upd in refs.items():
        key = 'ds:' + ref
        if upd and state.get(key) == upd: continue
        tag = re.sub(r'[^A-Za-z0-9]+', '_', ref)
        d = os.path.join(dl, tag); shutil.rmtree(d, ignore_errors=True)
        rc, out, err = sh(KG + ['datasets', 'download', '-d', ref, '-p', d, '--unzip', '-o', '-q'], 900)
        if rc: log(work, 'download failed', ref, (err or out).strip()[:150]); continue
        n = copy_csvs(work, d, tag); got += 1
        state[key] = upd or datetime.datetime.now().isoformat()
        log(work, f'dataset {ref}: {n} csv')
    for s in KSORTS:
        rc, out, err = sh(KG + ['kernels', 'list', '--competition', COMP, '--sort-by', s, '--page-size', '20', '--csv'], 120)
        if rc: log(work, 'kernel list failed:', (err or out).strip()[:200]); continue
        for r in rows(out, 'ref'):
            ref = col(r, 'ref'); upd = col(r, 'lastRunTime')
            if not ref: continue
            key = 'k:' + ref
            if upd and state.get(key) == upd: continue
            tag = 'nb_' + re.sub(r'[^A-Za-z0-9]+', '_', ref)
            d = os.path.join(dl, tag); shutil.rmtree(d, ignore_errors=True)
            rc2, o2, e2 = sh(KG + ['kernels', 'output', ref, '-p', d, '-o', '-q'], 900)
            if rc2: continue
            n = copy_csvs(work, d, tag); got += 1
            state[key] = upd or datetime.datetime.now().isoformat()
            if n: log(work, f'notebook {ref}: {n} csv')
    log(work, f'fetched {got} new/updated sources')


def best_submitted(work):
    rc, out, err = sh(KG + ['competitions', 'submissions', '-c', COMP, '--csv'], 120)
    if rc: log(work, 'could not read submissions:', (err or out).strip()[:200]); return None
    best = None
    for r in rows(out, 'fileName'):
        v = col(r, 'publicScore', 'public_score')
        if 'error' in (col(r, 'status') or '').lower(): continue
        try: v = float(v)
        except (TypeError, ValueError): continue
        best = v if best is None else min(best, v)
    return best


def maybe_git(work, a):
    if not a.git: return
    logs = os.path.join(a.git, 'santa', 'logs'); os.makedirs(logs, exist_ok=True)
    shutil.copy(os.path.join(work, 'auto.log'), os.path.join(logs, 'auto.log'))
    for cmd in (['git', '-C', a.git, 'add', 'santa/logs/auto.log'],
                ['git', '-C', a.git, 'commit', '-q', '-m', 'santa auto log ' + datetime.datetime.now().strftime('%Y-%m-%d %H:%M')],
                ['git', '-C', a.git, 'push', '-q']):
        sh(cmd, 120)


def cycle(a, state):
    work = a.work
    for d in ('sources', 'out'): os.makedirs(os.path.join(work, d), exist_ok=True)
    puz = os.path.join(work, 'sources', 'puzzles.csv')
    if not os.path.exists(puz): log(work, 'missing', puz); return
    log(work, '--- cycle start')
    fetch(work, state)
    py = [sys.executable, '-W', 'ignore']
    best_csv = os.path.join(work, 'best.csv')
    rc, out, err = sh(py + [os.path.join(HERE, 'santa.py'), 'merge', puz, best_csv, os.path.join(work, 'sources')], 3600)
    m = re.search(r'merged score (\d+)', out)
    if not m: log(work, 'merge failed', (out + err).strip()[-300:]); return
    score = int(m.group(1)); log(work, 'merged score', score)
    rc, o1, e1 = sh(py + [os.path.join(HERE, 'santa.py'), 'validate', puz, best_csv], 1800)
    rc2, o2, e2 = sh(py + [os.path.join(HERE, 'verify2.py'), puz, best_csv], 1800)
    if 'SAFE TO SUBMIT' not in o1 or rc2 != 0 or f'score {score}' not in o2:
        log(work, 'VALIDATION FAILED, not submitting', (o1 + e1)[-200:], (o2 + e2)[-200:]); return
    best = best_submitted(work)
    floor = min(x for x in (best, state.get('last_submitted')) if x is not None) if (best is not None or state.get('last_submitted')) else None
    log(work, f'candidate {score}, best on Kaggle {best}, last auto-submitted {state.get("last_submitted")}')
    if floor is None: log(work, 'cannot read Kaggle history, not submitting to be safe'); return
    if score >= floor: log(work, 'not better, no submission'); return
    f = os.path.join(work, 'out', f'submission_{score}.csv'); shutil.copy(best_csv, f)
    if a.dry_run: log(work, 'DRY RUN: would submit', f); return
    rc3, o3, e3 = sh(KG + ['competitions', 'submit', '-c', COMP, '-f', f, '-m', f'auto {score}'], 900)
    if rc3 == 0: state['last_submitted'] = score; log(work, 'SUBMITTED', score)
    else: log(work, 'submit failed', (o3 + e3).strip()[:300])


def main():
    global KG
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default=r'C:\santa_work')
    ap.add_argument('--loop', action='store_true'); ap.add_argument('--once', action='store_true')
    ap.add_argument('--every', type=int, default=60, help='minutes between cycles')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--git', default='', help='path to a local clone of your (private) repo to push the log to')
    a = ap.parse_args(); KG = kaggle_exe()
    sf = os.path.join(a.work, 'auto_state.json')
    state = json.load(open(sf)) if os.path.exists(sf) else {}
    while True:
        try: cycle(a, state)
        except Exception as e: log(a.work, 'cycle error:', repr(e)[:300])
        json.dump(state, open(sf, 'w'))
        maybe_git(a.work, a)
        if not a.loop: break
        time.sleep(a.every * 60)


if __name__ == '__main__': main()
