# turn a set of derivations (v <- a op b) into a 48-register program
def schedule1(p, chosen, order_hint=None, mode=0, rnd=None):
    """chosen: dict v -> (op,a,b). returns program or None"""
    starts=p['start']; T=set(p['targets'])
    need={v for v in chosen}
    # consumers count
    deps={v:{chosen[v][1],chosen[v][2]} for v in chosen}
    users={}
    for v,(op,a,b) in chosen.items():
        for x in {a,b}: users.setdefault(x,set()).add(v)
    avail=set(starts); done=set()
    loc={}  # value -> register
    for i,s in enumerate(starts): loc.setdefault(s,i)
    free=[r for r in range(47,len(starts)-1,-1)]
    remaining={x:len(users.get(x,())) for x in set(starts)|need}
    prog=[]
    pending=set(need)
    rank={v:i for i,v in enumerate(order_hint)} if order_hint else {}
    # free start registers that are never used
    for i,s in enumerate(starts):
        if remaining.get(s,0)==0 and loc.get(s)==i and s not in need: free.append(i); loc.pop(s,None)
    while pending:
        ready=[v for v in pending if deps[v]<=avail]
        if not ready: return None
        # prefer instructions that free registers, then hint order
        def score(v):
            fr=sum(1 for x in deps[v] if remaining[x]==1 and x in loc)
            if mode==1: return (rank.get(v,0),)
            if mode==2: return (-fr, rnd.random())
            return (-fr, rank.get(v,0))
        v=min(ready,key=score)
        op,a,b=chosen[v]
        ra,rb=loc[a],loc[b]
        for x in {a,b}:
            remaining[x]-=1
        # registers freed by this instruction
        freed=[loc[x] for x in {a,b} if remaining[x]==0 and x in loc]
        if remaining.get(v,0)>0 or True:
            if freed: d=freed[0]
            elif free: d=free.pop()
            else: return None
        for x in {a,b}:
            if remaining[x]==0 and x in loc:
                r=loc.pop(x)
                if r!=d: free.append(r)
        prog.append([op,ra,rb,d])
        avail.add(v); pending.discard(v)
        if remaining.get(v,0)>0: loc[v]=d
        else: free.append(d)
    return prog

import random
def schedule(p, chosen, order_hint=None, tries=30):
    for mode in (1,0):
        pr=schedule1(p,chosen,order_hint,mode)
        if pr: return pr
    rnd=random.Random(1)
    for _ in range(tries):
        pr=schedule1(p,chosen,order_hint,2,rnd)
        if pr: return pr
    return None
