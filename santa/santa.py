"""Santa 2026 Elf Calculator toolkit.
  python santa.py validate PUZZLES.csv SUB.csv
  python santa.py merge PUZZLES.csv OUT.csv SRC_DIR_OR_CSV [...]      per-puzzle shortest valid program from every id,program CSV found
  python santa.py pool PUZZLES.csv POOL.pkl SRC_DIR_OR_CSV [...]       keep all distinct valid programs (<=15% above best) for recombination
  python santa.py recomb PUZZLES.csv POOL.pkl WINS.jsonl [--tl 30] [--workers 8] [--shard i/n]
  python santa.py apply PUZZLES.csv BASE.csv WINS.jsonl OUT.csv          merge recombination wins into a submission
"""
import sys, os, glob, json, pickle, time, argparse, zipfile, gzip, io, csv
from elf import load_puzzles, check, load_sub, write_sub
from sched import schedule
csv.field_size_limit(10**9)

def iter_csvs(srcs):
    for s in srcs:
        files = [s] if os.path.isfile(s) else glob.glob(os.path.join(s, '**', '*'), recursive=True)
        for f in files:
            try:
                if f.endswith('.csv'):
                    yield f, open(f, encoding='utf-8-sig', newline='').read()
                elif f.endswith('.csv.gz'):
                    yield f, gzip.open(f, 'rt', encoding='utf-8-sig').read()
                elif f.endswith('.zip'):
                    z = zipfile.ZipFile(f)
                    for m in z.namelist():
                        if m.endswith('.csv'): yield f + '::' + m, z.read(m).decode('utf-8-sig')
            except Exception:
                pass

def parse(text):
    # any CSV with 'id' and 'program' columns (submissions, best_programs.csv, ...)
    head = text.split('\n', 1)[0].lstrip('\ufeff')
    cols = [c.strip().strip('"') for c in head.split(',')]
    if 'id' not in cols or 'program' not in cols: return None
    S = {}
    for r in csv.DictReader(io.StringIO(text)):
        try: S[r['id']] = json.loads(r['program'])
        except Exception: pass
    return S

def collect(P, srcs, keep_all=False):
    best, pool = {}, {k: {} for k in P}
    for name, text in iter_csvs(srcs):
        S = parse(text)
        if not S: continue
        nb = 0
        for k, prog in S.items():
            if k not in P or not isinstance(prog, list) or len(prog) > 4096: continue
            key = json.dumps(prog, separators=(',', ':'))
            if key in pool[k]: continue
            if not check(P[k], prog)[0]: continue
            pool[k][key] = len(prog)
            if k not in best or len(prog) < len(best[k]): best[k] = prog; nb += 1
        if nb: print(f'{nb:5d} new bests  {name}')
    return best, pool

def recomb_values(p, prog):
    R = [None] * 48
    for i, v in enumerate(p['start']): R[i] = v
    out = []
    for op, i, j, d in prog:
        a, b = R[i], R[j]
        v = a + b if op == '+' else a - b if op == '-' else a * b if op == '*' else a // b
        R[d] = v; out.append((op, a, b, v))
    return out

def closure_edges(Ul, S0):
    """every a op b = v with a, b, v all among the known values (numpy when available)"""
    Us = set(Ul); edges = {}
    def add(v, e):
        if v not in S0 and v != e[1] and v != e[2]: edges.setdefault(v, set()).add(e)
    try:
        import numpy as np
        A = np.array(Ul, dtype=np.int64); n = len(A)
        for i in range(n):
            a = int(A[i])
            for op, row in (('+', A + a), ('-', a - A)):
                hit = np.nonzero(np.isin(row, A, assume_unique=False) & (row > 0))[0]
                for j in hit:
                    b = int(A[j]); add(a + b if op == '+' else a - b, (op, a, b))
            lim = A[-1] // a if a else 0
            m = np.nonzero(A <= lim)[0]
            if len(m):
                row = A[m] * a; hit = np.nonzero(np.isin(row, A))[0]
                for j in hit: b = int(A[m[j]]); add(a * b, ('*', a, b))
            hit = np.nonzero((A > 0) & (a % np.where(A > 0, A, 1) == 0))[0]
            for j in hit:
                b = int(A[j]); v = a // b
                if v in Us: add(v, ('/', a, b))
        return edges
    except ImportError:
        pass
    for a in Ul:
        for b in Ul:
            for op, v in (('+', a + b), ('-', a - b), ('*', a * b)):
                if v in Us: add(v, (op, a, b))
            if a % b == 0 and a // b in Us: add(a // b, ('/', a, b))
    return edges

def recomb_solve(p, progs, tl, workers):
    from ortools.sat.python import cp_model
    best = progs[0]; S0 = set(p['start']); U = set(S0)
    for pr in progs:
        for op, a, b, v in recomb_values(p, pr): U.add(v)
    Ul = sorted(U); Us = set(Ul); edges = closure_edges(Ul, S0)
    m = cp_model.CpModel(); X = {v: m.NewBoolVar('') for v in Ul if v not in S0}; n = len(Ul)
    pos = {v: (0 if v in S0 else m.NewIntVar(1, n, '')) for v in Ul}; Y = {}
    for v, es in edges.items():
        lits = []
        for e in es:
            y = m.NewBoolVar(''); Y[(v, e)] = y; lits.append(y)
            for x in (e[1], e[2]):
                if x in X: m.AddImplication(y, X[x]); m.Add(pos[v] >= pos[x] + 1).OnlyEnforceIf(y)
        m.AddBoolOr(lits).OnlyEnforceIf(X[v])
    for v in X:
        if v not in edges: m.Add(X[v] == 0)
    for t in p['targets']:
        if t not in S0: m.Add(X[t] == 1)
    m.Minimize(sum(X.values()))
    hs = {}
    for i, (op, a, b, v) in enumerate(recomb_values(p, best)):
        if v not in S0 and v not in hs: hs[v] = (i + 1, (op, a, b))
    for v in X: m.AddHint(X[v], 1 if v in hs else 0)
    for (v, e), y in Y.items(): m.AddHint(y, 1 if v in hs and hs[v][1] == e else 0)
    for v, (i, _) in hs.items(): m.AddHint(pos[v], i)
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = tl; s.parameters.num_workers = workers
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE): return None
    chosen = {}
    for (v, e), y in Y.items():
        if s.Value(X[v]) and s.Value(y) and v not in chosen: chosen[v] = e
    order = sorted(chosen, key=lambda v: s.Value(pos[v]))
    prog = schedule(p, chosen, order)
    if prog and check(p, prog)[0] and len(prog) < len(best): return prog
    return None

def main():
    a = sys.argv[1:]
    if not a: print(__doc__); return
    cmd = a[0]; P = load_puzzles(a[1])
    if cmd == 'validate':
        S = load_sub(a[2]); tot = bad = 0
        for k in P:
            if k not in S: print('missing', k); bad += 1; continue
            ok, msg = check(P[k], S[k])
            if not ok: print(k, msg); bad += 1
            tot += len(S[k])
        print('score', tot, 'invalid', bad, '-> SAFE TO SUBMIT' if bad == 0 else '-> DO NOT SUBMIT')
    elif cmd == 'merge':
        best, _ = collect(P, a[3:])
        miss = [k for k in P if k not in best]
        if miss: print('WARNING: no valid program for', len(miss), 'puzzles'); return
        write_sub(a[2], best); print('merged score', sum(map(len, best.values())), '->', a[2])
    elif cmd == 'pool':
        best, pool = collect(P, a[3:])
        b = {k: min(v.values()) for k, v in pool.items() if v}
        out = {k: [json.loads(s) for s, L in sorted(v.items(), key=lambda x: x[1]) if L <= b[k] * 1.15][:60] for k, v in pool.items() if v}
        pickle.dump(out, open(a[2], 'wb')); print('pool saved; best sum', sum(b.values()))
    elif cmd == 'recomb':
        ap = argparse.ArgumentParser(); ap.add_argument('--tl', type=float, default=30); ap.add_argument('--workers', type=int, default=8)
        ap.add_argument('--shard', default='0/1'); o = ap.parse_args(a[4:])
        pool = pickle.load(open(a[2], 'rb')); wins = a[3]; si, sn = map(int, o.shard.split('/'))
        done = set()
        if os.path.exists(wins + '.done'): done = set(open(wins + '.done').read().split())
        div = lambda k: sum(1 for pr in pool[k] if len(pr) <= len(pool[k][0]) * 1.04)
        ks = sorted(pool, key=lambda k: (-div(k), len(pool[k][0])))
        ks = [k for i, k in enumerate(ks) if i % sn == si]
        for k in ks:
            if k in done: continue
            t = time.time(); prog = None
            try: prog = recomb_solve(P[k], pool[k], o.tl, o.workers)
            except Exception as e: print(k, 'error', e)
            if prog:
                open(wins, 'a').write(json.dumps({'id': k, 'program': prog}) + '\n')
                print(f'WIN {k} {len(pool[k][0])} -> {len(prog)}', flush=True)
            else: print(f'{k} {len(pool[k][0])} no gain {time.time() - t:.0f}s', flush=True)
            open(wins + '.done', 'a').write(k + '\n')
    elif cmd == 'apply':
        S = load_sub(a[2]); n = 0
        for line in open(a[3]):
            r = json.loads(line); k, prog = r['id'], r['program']
            if check(P[k], prog)[0] and len(prog) < len(S[k]): S[k] = prog; n += 1
        write_sub(a[4], S); print(n, 'wins applied; score', sum(len(S[k]) for k in P), '->', a[4])

if __name__ == '__main__': main()
