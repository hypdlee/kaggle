"""Deep per-target rebuild (meet-in-the-middle) for Santa 2026. Uses the GPU via CuPy if installed.

For every target t of a puzzle, take its private chain C (the instructions used only to build t),
drop it, and search for a derivation of t from everything else the program already computes
(start values + all other intermediates) using fewer instructions than C. Forward sets F0/F1/F2
(values reachable in 0/1/2 new instructions) meet backward sets (values that would give t in
1-3 more instructions). The search tries several derivation shapes up to 5 instructions,
including chains that double or square an intermediate value. It can miss other shapes
that share intermediate values. Each win is
rescheduled into 48 registers, replayed, and written to WINS.jsonl (same format as santa.py
recomb, so `santa.py apply` merges it).

  python deep.py PUZZLES.csv SUB.csv WINS.jsonl [--depth 5] [--min-chain 3] [--shard i/n] [--ids a,b] [--limit N]

GPU: pip install cupy-cuda12x (match your CUDA). Without it, NumPy on CPU is used (much slower at depth 5).
"""
import sys, os, json, time, argparse, collections, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from elf import load_puzzles, load_sub, check
from sched import schedule
import numpy as np
try:
    import cupy as xp
    xp.zeros(1); GPU = True
except Exception:
    xp = np; GPU = False

CHUNK = 1 << 24 if GPU else 1 << 22     # pairs per vectorized step


def to_np(a): return a.get() if GPU else a


def run(p, prog):
    """values in program order with first producer; consumer counts"""
    R = list(p['start']) + [None] * (48 - len(p['start'])); S0 = set(p['start']); prod = {}; order = []
    for op, i, j, d in prog:
        a, b = R[i], R[j]
        v = a + b if op == '+' else a - b if op == '-' else a * b if op == '*' else a // b
        R[d] = v
        if v not in prod and v not in S0: prod[v] = (op, a, b); order.append(v)
    return prod, order


def private_chain(t, prod, users, T):
    C, st = set(), [t]
    while st:
        v = st.pop()
        if v in C or v not in prod: continue
        C.add(v)
        for x in set(prod[v][1:]):
            if x in prod and users[x] == 1 and x not in T: st.append(x)
    return C


def descendants(t, prod, order):
    D = {t}
    for v in order:
        if prod[v][1] in D or prod[v][2] in D: D.add(v)
    return D


def uniq(a):
    return xp.unique(a) if a.size else a


def member(s, q):
    if s.size == 0 or q.size == 0: return xp.zeros(q.shape, dtype=bool)
    i = xp.searchsorted(s, q); i = xp.minimum(i, s.size - 1)
    return s[i] == q


def inv(Q, O, L, *, allow_same=False):
    """Yield predecessors of Q using an operand from O, or the predecessor twice."""
    step = max(1, CHUNK // max(1, O.size))
    for s in range(0, Q.size, step):
        q = Q[s:s + step, None]; o = O[None, :]
        outs = [q - o, q + o, o - q]
        m = (q % o) == 0; outs.append(xp.where(m, q // o, 0))
        safe = o <= (L // q); outs.append(xp.where(safe, q * o, 0))
        m2 = (o % q) == 0; outs.append(xp.where(m2, o // q, 0))
        if allow_same:
            roots = xp.rint(xp.sqrt(q.astype(xp.float64))).astype(xp.int64)
            outs.append(xp.where(roots * roots == q, roots, 0))
            outs.append(xp.where(q % 2 == 0, q // 2, 0))
        r = xp.concatenate([x.ravel() for x in outs])
        yield r[(r >= 1) & (r <= L)]


def inverse_set(Q, O, L, *, allow_same=False):
    if Q.size == 0:
        return Q
    return uniq(xp.concatenate(list(inv(Q, O, L, allow_same=allow_same))))


def fwd(B, L):
    """F1 = B op B, F2 = F1 op (B or itself); sorted unique arrays"""
    F1 = uniq(xp.concatenate([c for c in inv(B, B, L)])) if B.size else B   # inv(B,B) == B op B
    parts = [c for c in inv(F1, B, L)]
    parts.append(F1 * 2); parts.append(xp.where(F1 <= int(L ** 0.5) + 1, F1 * F1, 0))
    F2 = uniq(xp.concatenate(parts)); F2 = F2[(F2 >= 1) & (F2 <= L)]
    return F1, F2


def explain(q, r, O, L, *, allow_same=False):
    """Reconstruct an instruction using r and an operand from O, or r twice."""
    if allow_same:
        if q == 2 * r: return ('+', r, r)
        if q == r * r: return ('*', r, r)
    for o in to_np(O).tolist():
        if q == r + o: return ('+', r, o)
        if q == r - o: return ('-', r, o)
        if q == o - r: return ('-', o, r)
        if q == r * o: return ('*', r, o)
        if r % o == 0 and q == r // o: return ('/', r, o)
        if o % r == 0 and q == o // r: return ('/', o, r)
    return None


def derive(v, i, B, F1, L):
    """instructions building v from B in i steps (v in F_i). list of (value, (op,a,b))"""
    if i == 0: return []
    if i == 1:
        Bn = to_np(B)
        for a in Bn.tolist():
            for r in (v - a, v + a, a - v):
                if 1 <= r <= L and xp.any(B == r):
                    if v == a + r: return [(v, ('+', a, r))]
                    if v == a - r: return [(v, ('-', a, r))]
                    if v == r - a: return [(v, ('-', r, a))]
            if v % a == 0 and xp.any(B == v // a): return [(v, ('*', a, v // a))]
            if a % v == 0 and xp.any(B == a // v): return [(v, ('/', a, a // v))]
            if v * a <= L and xp.any(B == v * a): return [(v, ('/', v * a, a))]
        return None
    # i == 2: v = x op c, x in F1, c in B (or c == x)
    for x in (v // 2,) if v % 2 == 0 else ():
        if bool(member(F1, xp.asarray([x]))[0]): return derive(x, 1, B, F1, L) + [(v, ('+', x, x))]
    root = math.isqrt(v)
    if root * root == v and bool(member(F1, xp.asarray([root]))[0]):
        return derive(root, 1, B, F1, L) + [(v, ('*', root, root))]
    for r in inv(xp.asarray([v]), B, L):
        hit = r[member(F1, r)]
        if hit.size:
            x = int(hit[0]); return derive(x, 1, B, F1, L) + [(v, explain(v, x, B, L))]
    return None


def search(t, B, L, D):
    """Find a derivation of t of at most D instructions among the supported shapes."""
    if not B:
        return None
    B = xp.asarray(sorted(B), dtype=xp.int64); tq = xp.asarray([t], dtype=xp.int64)
    F1, F2 = fwd(B, L) if D >= 2 else (inverse_set(B, B, L), xp.zeros(0, xp.int64))
    F = [B, F1, F2]

    def hit(Q, i):
        if i > 2 or F[i].size == 0: return None
        m = member(F[i], Q)
        return int(Q[m][0]) if bool(m.any()) else None

    def stream_hit(Q, O, i, *, allow_same):
        for r in inv(Q, O, L, allow_same=allow_same):
            h = hit(r, i)
            if h is not None: return h
        return None

    R1B = inverse_set(tq, B, L, allow_same=True)
    lazy = {}
    def R2F1():
        if 'a' not in lazy: lazy['a'] = inverse_set(tq, F1, L)
        return lazy['a']
    def R2BB():
        if 'b' not in lazy: lazy['b'] = inverse_set(R1B, B, L, allow_same=True)
        return lazy['b']
    for k in range(1, D + 1):
        # shapes: (backward cost cb, backward set, forward level k-cb)
        if k <= 2 and hit(tq, k) is not None: return derive(t, k, B, F1, L)
        if 1 <= k - 1 <= 2 or k == 1:
            h = hit(R1B, k - 1)
            if h is not None:
                return derive(h, k - 1, B, F1, L) + [(t, explain(t, h, B, L, allow_same=True))]
        if k >= 2 and k - 2 <= 2:
            h = hit(R2F1(), k - 2)
            if h is not None:
                o = next(int(x[member(F1, x)][0]) for x in inv(xp.asarray([t]), xp.asarray([h]), L) if bool(member(F1, x).any()))
                return derive(h, k - 2, B, F1, L) + derive(o, 1, B, F1, L) + [(t, explain(t, h, xp.asarray([o]), L))]
            h = hit(R2BB(), k - 2)
            if h is not None:
                q = next(x for x in to_np(R1B).tolist() if explain(x, h, B, L, allow_same=True))
                return derive(h, k - 2, B, F1, L) + [
                    (q, explain(q, h, B, L, allow_same=True)),
                    (t, explain(t, q, B, L, allow_same=True)),
                ]
        if k >= 3 and k - 3 <= 2:
            # t <- q (1 instr, operand in B) <- r (2 instr: operand in F1)
            for Qs, O, kind in ((R1B, F1, 'BF'), (R2F1(), B, 'FB'), (R2BB(), B, 'BB')):
                h = stream_hit(Qs, O, k - 3, allow_same=kind != 'BF')
                if h is not None: return rebuild3(t, h, kind, k - 3, B, F1, R1B, R2F1(), R2BB(), L)
        if k == 5 and F2.size:
            # (2,2): t = x op y, x, y in F2
            for r in inv(tq, F2, L):
                h = hit(r, 2)
                if h is not None:
                    o = next(int(x[member(F2, x)][0]) for x in inv(tq, xp.asarray([h]), L) if bool(member(F2, x).any()))
                    return derive(h, 2, B, F1, L) + derive(o, 2, B, F1, L) + [(t, explain(t, h, xp.asarray([o]), L))]
    return None


def rebuild3(t, h, kind, i, B, F1, R1B, R2F1, R2BB, L):
    """reconstruct a backward-3 shape ending in forward value h (in F_i)"""
    base = derive(h, i, B, F1, L)
    if kind == 'BF':      # t <-B- q <-F1- h
        for q in to_np(R1B).tolist():
            final = explain(t, q, B, L, allow_same=True)
            if any(bool((x == h).any()) for x in inv(xp.asarray([q]), F1, L)):
                o = next(x for x in to_np(F1).tolist() if explain(q, h, xp.asarray([x]), L))
                return base + derive(o, 1, B, F1, L) + [(q, explain(q, h, xp.asarray([o]), L)), (t, final)]
    if kind == 'FB':      # t <-F1- q <-B- h
        for q in to_np(R2F1).tolist():
            step = explain(q, h, B, L, allow_same=True)
            if step:
                o = next(int(x[member(F1, x)][0]) for x in inv(xp.asarray([t]), xp.asarray([q]), L) if bool(member(F1, x).any()))
                return base + [(q, step)] + derive(o, 1, B, F1, L) + [(t, explain(t, q, xp.asarray([o]), L))]
    if kind == 'BB':      # t <-B- q1 <-B- q2 <-B- h
        for q2 in to_np(R2BB).tolist():
            first = explain(q2, h, B, L, allow_same=True)
            if first:
                for q1 in to_np(R1B).tolist():
                    second = explain(q1, q2, B, L, allow_same=True)
                    if second:
                        final = explain(t, q1, B, L, allow_same=True)
                        return base + [(q2, first), (q1, second), (t, final)]
    return None


def topo(chosen, S0):
    out, seen = [], set()
    def go(v):
        st = [(v, 0)]
        while st:
            x, s = st.pop()
            if x in seen or x in S0 or x not in chosen: continue
            if s == 0:
                st.append((x, 1))
                for y in chosen[x][1:]: st.append((y, 0))
            else: seen.add(x); out.append(x)
    for v in list(chosen): go(v)
    return out


def improve(p, prog, D, min_chain, log):
    best = prog; S0 = set(p['start']); T = set(p['targets']); L = p['limit']
    tried = set()
    while True:
        prod, order = run(p, best)
        users = collections.Counter(x for v in prod for x in set(prod[v][1:]))
        cand = []
        for t in T:
            if t in S0 or t in tried or t not in prod: continue
            C = private_chain(t, prod, users, T)
            if len(C) >= min_chain: cand.append((len(C), t, C))
        if not cand: return best
        cand.sort(reverse=True); won = False
        for c, t, C in cand:
            tried.add(t)
            Dd = descendants(t, prod, order)
            B = (S0 | set(prod)) - C - Dd
            t0 = time.time()
            der = search(t, B, L, min(D, c - 1))
            if not der or any(e is None for _, e in der): continue
            chosen = {v: e for v, e in prod.items() if v not in C}
            for v, e in der:
                if v not in S0 and v not in B: chosen[v] = e
            new = schedule(p, chosen, topo(chosen, S0))
            if new and check(p, new)[0] and len(new) < len(best):
                log(f'  target chain {c} -> {len(der)} new instr ({time.time() - t0:.1f}s): {len(best)} -> {len(new)}')
                best = new; won = True; break
        if not won: return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('puzzles'); ap.add_argument('sub'); ap.add_argument('wins')
    ap.add_argument('--depth', type=int, default=5); ap.add_argument('--min-chain', type=int, default=3)
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--ids', default=''); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    P = load_puzzles(a.puzzles); S = load_sub(a.sub); si, sn = map(int, a.shard.split('/'))
    done = set(open(a.wins + '.done').read().split()) if os.path.exists(a.wins + '.done') else set()
    ks = a.ids.split(',') if a.ids else [k for i, k in enumerate(sorted(P)) if i % sn == si]
    ks = [k for k in ks if k not in done]
    if a.limit: ks = ks[:a.limit]
    print(f'{"GPU (CuPy)" if GPU else "CPU (NumPy)"}  depth {a.depth}  {len(ks)} puzzles', flush=True)
    gain = 0
    failed = 0
    for k in ks:
        t = time.time()
        try:
            b = S[k]
            new = improve(P[k], b, a.depth, a.min_chain, lambda m: print(k, m, flush=True))
        except Exception as exc:
            failed += 1
            print(f'{k} error {exc!r}; will retry on resume', file=sys.stderr, flush=True)
            continue
        if len(new) < len(b):
            gain += len(b) - len(new)
            open(a.wins, 'a').write(json.dumps({'id': k, 'program': new}) + '\n')
            print(f'WIN {k} {len(b)} -> {len(new)}  (total gain {gain})', flush=True)
        else: print(f'{k} {len(b)} no gain {time.time() - t:.0f}s', flush=True)
        open(a.wins + '.done', 'a').write(k + '\n')
    print('total gain', gain)
    if failed:
        print(f'{failed} puzzle(s) failed', file=sys.stderr)
    return int(failed != 0)


if __name__ == '__main__': raise SystemExit(main())
