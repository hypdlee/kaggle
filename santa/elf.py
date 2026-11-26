import csv, json, sys
csv.field_size_limit(10**9)
def load_puzzles(path):
    P={}
    with open(path,newline='') as f:
        for r in csv.DictReader(f):
            P[r['id']]=dict(start=json.loads(r['starting_values']),targets=json.loads(r['targets']),
                           limit=int(r['value_limit']),regs=int(r['registers']))
    return P
def check(p, prog):
    """return (ok, msg). prog: list of [op,i,j,d]"""
    if len(prog)>4096: return False,'too long'
    R=[None]*48
    for k,v in enumerate(p['start']): R[k]=v
    seen=set(v for v in p['start'] if v is not None)
    L=p['limit']
    for n,ins in enumerate(prog):
        if not (isinstance(ins,(list,tuple)) and len(ins)==4): return False,f'{n}: bad instr'
        op,i,j,d=ins
        if op not in '+-*/' or len(op)!=1: return False,f'{n}: bad op'
        for x in (i,j,d):
            if type(x) is not int or not 0<=x<48: return False,f'{n}: bad reg'
        a,b=R[i],R[j]
        if a is None or b is None: return False,f'{n}: undefined'
        if op=='+': v=a+b
        elif op=='-': v=a-b
        elif op=='*': v=a*b
        else:
            if a%b: return False,f'{n}: inexact div'
            v=a//b
        if v<1 or v>L: return False,f'{n}: out of range {v}'
        R[d]=v; seen.add(v)
    miss=[t for t in p['targets'] if t not in seen]
    if miss: return False,f'missing {len(miss)} targets'
    return True,'ok'
def load_sub(path):
    S={}
    with open(path,newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            try: S[r['id']]=json.loads(r['program'])
            except Exception: pass
    return S
def write_sub(path, S):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['id','program'])
        for k in sorted(S): w.writerow([k,json.dumps(S[k],separators=(',',':'))])
if __name__=='__main__':
    P=load_puzzles(sys.argv[1]); S=load_sub(sys.argv[2]); tot=0; bad=0
    for k in P:
        if k not in S: print('missing',k); bad+=1; continue
        ok,m=check(P[k],S[k])
        if not ok: print(k,m); bad+=1
        tot+=len(S[k])
    print('score',tot,'invalid',bad)
