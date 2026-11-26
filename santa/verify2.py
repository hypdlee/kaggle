"""Second, independently written replay check. Usage: python verify2.py puzzles.csv submission.csv"""
import csv, json, sys
csv.field_size_limit(10**9)
P = {r['id']: r for r in csv.DictReader(open(sys.argv[1], newline=''))}
seen_ids, tot = set(), 0
for r in csv.DictReader(open(sys.argv[2], newline='', encoding='utf-8')):
    p = P[r['id']]; prog = json.loads(r['program']); L = int(p['value_limit'])
    assert len(prog) <= 4096 and len(r['program'].encode()) <= 131072
    reg = dict(enumerate(json.loads(p['starting_values']))); have = set(reg.values())
    for op, i, j, d in prog:
        assert op in ('+', '-', '*', '/') and all(type(x) is int and 0 <= x <= 47 for x in (i, j, d))
        a, b = reg[i], reg[j]
        if op == '+': v = a + b
        elif op == '-': v = a - b
        elif op == '*': v = a * b
        else: assert a % b == 0; v = a // b
        assert 1 <= v <= L; reg[d] = v; have.add(v)
    assert set(json.loads(p['targets'])) <= have, r['id']
    seen_ids.add(r['id']); tot += len(prog)
assert seen_ids == set(P), 'id set mismatch'
print('verify2 OK', len(seen_ids), 'puzzles, score', tot)
