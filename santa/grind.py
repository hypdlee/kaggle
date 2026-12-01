"""Santa 2026: continuous parallel search for programs nobody else has.

Runs forever, one CP-SAT recombination per puzzle per process:
  * pools every valid program for each puzzle from WORK\\sources (all the datasets and notebooks
    your auto loop downloads),
  * recombines them into new, shorter programs (CP-SAT picks the smallest set of values that still
    produces every target, then the register scheduler fits it into 48 registers),
  * each round uses a different random mix of programs and a longer time limit,
  * every win is checked, logged, and written to WORK\\sources\\grind_wins.csv, so the hourly
    auto_win.py loop validates and submits it automatically.

Usage (second PowerShell window, leave auto_win.py running in the first):
  python -W ignore grind.py --work C:\\santa_work
  python -W ignore grind.py --work C:\\santa_work --procs 12      # choose how many CPU cores to use

Safe to stop with Ctrl+C at any time; wins are kept and it resumes where it was.
"""
import argparse, json, os, random, sys, time, datetime, warnings
warnings.filterwarnings('ignore')            # also applies inside the worker processes
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from elf import load_puzzles, check
import santa

TL_ROUNDS = [20, 60, 180, 600]


def log(work, *a):
    line = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(line, flush=True)
    with open(os.path.join(work, 'grind.log'), 'a', encoding='utf-8') as f: f.write(line + '\n')


def task(args):
    k, p, progs, tl = args
    t = time.time()
    try: prog = santa.recomb_solve(p, progs, tl, 1)
    except Exception as e: return k, None, len(progs[0]), time.time() - t, repr(e)[:120]
    return k, prog, len(progs[0]), time.time() - t, None


def load_wins(path):
    W = {}
    if os.path.exists(path):
        for line in open(path, encoding='utf-8'):
            try: r = json.loads(line)
            except Exception: continue
            if r['id'] not in W or len(r['program']) < len(W[r['id']]): W[r['id']] = r['program']
    return W


def write_wins_csv(work, W):
    import csv
    f = os.path.join(work, 'sources', 'grind_wins.csv'); tmp = f + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['id', 'program'])
        for k in sorted(W): w.writerow([k, json.dumps(W[k], separators=(',', ':'))])
    os.replace(tmp, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default=r'C:\santa_work')
    ap.add_argument('--procs', type=int, default=max(1, cpu_count() - 1))
    ap.add_argument('--maxprog', type=int, default=60)
    ap.add_argument('--limit', type=int, default=0, help='only the first N puzzles (testing)')
    ap.add_argument('--rounds', type=int, default=0, help='stop after N rounds (0 = forever)')
    a = ap.parse_args()
    puz = os.path.join(a.work, 'sources', 'puzzles.csv')
    P = load_puzzles(puz)
    wins_f = os.path.join(a.work, 'grind_wins.jsonl')
    rnd = 0
    log(a.work, f'grind start: {a.procs} processes')
    while True:
        rnd += 1; tl = TL_ROUNDS[min(rnd - 1, len(TL_ROUNDS) - 1)]
        log(a.work, f'--- round {rnd}: loading all programs from sources (time limit {tl}s per puzzle)')
        best, pool = santa.collect(P, [os.path.join(a.work, 'sources')])
        W = load_wins(wins_f)
        rng = random.Random(rnd * 7919 + int(time.time()))
        tasks = []
        for k in P:
            progs = sorted((json.loads(s) for s in pool[k]), key=len)
            if k in W and (not progs or len(W[k]) < len(progs[0])): progs.insert(0, W[k])
            if not progs: continue
            if rnd > 1 and len(progs) > a.maxprog:   # later rounds: best + random mix of the rest
                rest = progs[1:]; rng.shuffle(rest); progs = [progs[0]] + sorted(rest[:a.maxprog - 1], key=len)
            progs = progs[:a.maxprog]
            div = sum(1 for pr in progs if len(pr) <= len(progs[0]) * 1.05)
            tasks.append((-div, -len(progs[0]), k, progs))
        tasks.sort()
        if a.limit: tasks = tasks[:a.limit]
        log(a.work, f'{len(tasks)} puzzles queued, current total {sum(len(v) for v in best.values())}')
        nwin = 0; done = 0; t0 = time.time()
        with Pool(a.procs) as pl:
            for k, prog, old, dt, err in pl.imap_unordered(task, [(k, P[k], progs, tl) for _, _, k, progs in tasks]):
                done += 1
                if prog and check(P[k], prog)[0] and len(prog) < old:
                    nwin += 1; W[k] = prog
                    with open(wins_f, 'a', encoding='utf-8') as fh: fh.write(json.dumps({'id': k, 'program': prog}) + '\n')
                    write_wins_csv(a.work, W)
                    log(a.work, f'WIN {k}: {old} -> {len(prog)} (saves {old - len(prog)})')
                if done % 10 == 0: log(a.work, f'round {rnd}: {done}/{len(tasks)} done, {nwin} wins, {time.time() - t0:.0f}s')
        log(a.work, f'round {rnd} finished: {nwin} wins, {len(W)} puzzles improved so far')
        if a.rounds and rnd >= a.rounds: break


if __name__ == '__main__': main()
