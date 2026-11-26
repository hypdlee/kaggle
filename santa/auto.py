"""Hourly auto-improve and auto-submit loop for Santa 2026, run on your own PC.

Each cycle:
  1. pulls Kaggle sources with the official Kaggle CLI: datasets matching the competition and the
     output files of the best public notebooks (skips anything unchanged since the last cycle)
  2. runs daily.sh: pulls public GitHub mirrors, merges every source, runs recombination on all
     CPU cores, and writes out/submission_<score>.csv only if two independent validators pass
  3. re-validates that file, compares it with your best submitted score on Kaggle, and submits
     only if it is strictly better

Usage (WSL2 / Linux, with ~/.kaggle/kaggle.json in place):
  python3 santa/auto.py --once               one cycle
  python3 santa/auto.py --loop               one cycle per hour, forever
  python3 santa/auto.py --once --dry-run     everything except the submission
Options: --work DIR (default ~/santa_work), --recomb-min N (default 35), --every MIN (default 60)
"""
import argparse, csv, datetime, io, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
COMP = 'santa-2026'
DATASET_QUERIES = ['santa 2026', 'elf calculator', 'santa-2026']
KERNEL_SORTS = ['scoreAscending', 'dateRun', 'voteCount']


def log(work, *a):
    line = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(line, flush=True)
    with open(os.path.join(work, 'auto.log'), 'a') as f: f.write(line + '\n')


def sh(cmd, timeout=900, **kw):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return 124, '', 'timeout'
    except FileNotFoundError as e:
        return 127, '', str(e)


def csv_rows(text):
    text = text.strip()
    i = text.find('ref')  # the CLI may print warnings before the CSV header
    if i > 0: text = text[text.rfind('\n', 0, i) + 1:]
    return list(csv.DictReader(io.StringIO(text)))


def col(row, *names):
    low = {k.lower().replace('_', ''): v for k, v in row.items() if k}
    for n in names:
        v = low.get(n.lower().replace('_', ''))
        if v not in (None, ''): return v
    return None


def fetch_kaggle(work):
    root = os.path.join(work, 'extra', 'kaggle'); os.makedirs(root, exist_ok=True)
    state_f = os.path.join(root, 'state.json')
    state = json.load(open(state_f)) if os.path.exists(state_f) else {}
    got = 0
    # datasets
    refs = {}
    for q in DATASET_QUERIES:
        rc, out, err = sh(['kaggle', 'datasets', 'list', '-s', q, '--sort-by', 'updated', '--max-size', '300000000', '--csv'], 120)
        if rc: log(work, 'dataset list failed:', err.strip()[:200]); continue
        for r in csv_rows(out):
            ref = col(r, 'ref')
            if ref and '/' in ref: refs[ref] = col(r, 'lastUpdated', 'last_updated') or ''
    for ref, upd in refs.items():
        key = 'ds:' + ref
        if state.get(key) == upd and upd: continue
        d = os.path.join(root, 'ds_' + ref.replace('/', '__'))
        rc, out, err = sh(['kaggle', 'datasets', 'download', '-d', ref, '-p', d, '--unzip', '-o', '-q'], 600)
        if rc == 0: state[key] = upd; got += 1
        else: log(work, 'dataset download failed', ref, err.strip()[:150])
    # public notebook outputs
    krefs = {}
    for s in KERNEL_SORTS:
        rc, out, err = sh(['kaggle', 'kernels', 'list', '--competition', COMP, '--sort-by', s, '--page-size', '40', '--csv'], 120)
        if rc: log(work, 'kernel list failed:', err.strip()[:200]); continue
        for r in csv_rows(out):
            ref = col(r, 'ref')
            if ref and '/' in ref: krefs[ref] = col(r, 'lastRunTime', 'last_run_time') or ''
    for ref, upd in krefs.items():
        key = 'k:' + ref
        if state.get(key) == upd and upd: continue
        d = os.path.join(root, 'k_' + ref.replace('/', '__'))
        os.makedirs(d, exist_ok=True)
        rc, out, err = sh(['kaggle', 'kernels', 'output', ref, '-p', d, '-o', '-q'], 600)
        if rc == 0: state[key] = upd; got += 1
        else: log(work, 'kernel output failed', ref, err.strip()[:150])
    # drop non-solution files from kernel outputs to save disk
    for dp, _, fs in os.walk(root):
        for f in fs:
            if not re.search(r'\.(csv|csv\.gz|zip|json)$', f): os.remove(os.path.join(dp, f))
    json.dump(state, open(state_f, 'w'))
    log(work, f'kaggle: {len(refs)} datasets, {len(krefs)} notebooks listed, {got} downloaded/updated')


def best_submitted(work):
    rc, out, err = sh(['kaggle', 'competitions', 'submissions', '-c', COMP, '--csv'], 120)
    if rc: log(work, 'could not read submissions:', err.strip()[:200]); return None
    text = out[out.find('fileName'):] if 'fileName' in out else out
    best = None
    for r in csv.DictReader(io.StringIO(text)):
        v = col(r, 'publicScore', 'public_score')
        st = (col(r, 'status') or '').lower()
        try: v = float(v)
        except (TypeError, ValueError): continue
        if 'error' in st: continue
        best = v if best is None else min(best, v)
    return best


def cycle(a):
    work = a.work; os.makedirs(os.path.join(work, 'out'), exist_ok=True)
    log(work, '--- cycle start')
    fetch_kaggle(work)
    rc, out, err = sh(['bash', os.path.join(HERE, 'daily.sh'), work, str(a.recomb_min)], timeout=a.recomb_min * 60 + 3600)
    for line in out.splitlines():
        if line.startswith(('merged score', 'WIN', 'READY', 'score', 'verify2', 'mirrors')): log(work, line)
    m = re.findall(r'READY (\S+)', out)
    if not m: log(work, 'no validated file this cycle', err.strip()[-300:]); return
    f = os.path.join(work, m[-1])
    puz = os.path.join(work, 'puzzles.csv')
    rc2, o2, e2 = sh([sys.executable, os.path.join(HERE, 'verify2.py'), puz, f], 300)
    if rc2: log(work, 'final re-check FAILED, not submitting:', (o2 + e2)[-300:]); return
    score = int(o2.split()[-1])
    best = best_submitted(work)
    log(work, f'candidate {score}, best submitted {best}')
    if best is not None and score >= best: log(work, 'not better, no submission'); return
    if best is None and not a.submit_without_history: log(work, 'cannot read Kaggle history, skipping submission to be safe'); return
    if a.dry_run: log(work, f'DRY RUN: would submit {f}'); return
    rc3, o3, e3 = sh(['kaggle', 'competitions', 'submit', '-c', COMP, '-f', f, '-m', f'auto {score}'], 600)
    log(work, 'SUBMITTED' if rc3 == 0 else 'submit failed', (o3 + e3).strip()[:300])
    if rc3 == 0:
        shutil.copy(f, os.path.join(work, 'out', 'last_submitted.csv'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default=os.path.expanduser('~/santa_work'))
    ap.add_argument('--loop', action='store_true'); ap.add_argument('--once', action='store_true')
    ap.add_argument('--every', type=int, default=60); ap.add_argument('--recomb-min', type=int, default=35)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--submit-without-history', action='store_true')
    a = ap.parse_args(); a.work = os.path.abspath(a.work); os.makedirs(a.work, exist_ok=True)
    if shutil.which('kaggle') is None: sys.exit('Kaggle CLI not found: pip install kaggle, and put your API token in ~/.kaggle/kaggle.json')
    while True:
        t0 = time.time()
        try: cycle(a)
        except Exception as e: log(a.work, 'cycle error:', repr(e))
        if not a.loop: break
        time.sleep(max(60, a.every * 60 - (time.time() - t0)))


if __name__ == '__main__':
    main()
