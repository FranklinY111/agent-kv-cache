"""Exact prefix accounting with an implicit compressed radix tree over PUBLIC anchors.
Only full static anchors are kept. A separate active scratch request may be discarded.
Tiny budgets here permit rescanning the frontier. No approximation of the token LCP.
"""
from functools import lru_cache
from itertools import permutations
from collections import Counter
from data import OUT,SEEDS,lines,write
from retrieve import D
from replay import prefix,lcp
from retention import forecasts

@lru_cache(None)
def depth(x,y):
    return lcp(prefix(x),prefix(y))
@lru_cache(None)
def potential(u,x):
    return max(depth(y,x) for y in permutations(u))
def size(x):return len(prefix(x))
def match(x,K):return max((depth(x,h) for h in K),default=0)
def freed(x,K):return size(x)-max((depth(x,h) for h in K if h!=x),default=0)
def volume(K):
    # Changing insertion order cannot change the number of unique token positions.
    seen=[]
    n=0
    for x in K:
        n+=size(x)-match(x,seen)
        seen.append(x)
    return n

def future_value(K,p):
    return sum(w*max((potential(u,h) for h in K),default=0) for u,w in p.items())
def prune(x,K,t,B,p,policy):
    active={**K,x:t}
    n=volume(active)
    dropped=0
    while n>B:
        if policy=='lru':
            victim=min(active,key=active.get)
        elif policy=='domain':
            # Domain-level one-step probability; not the KVFlow implementation.
            def priority(h):
                return sum(w for u,w in p.items() if any(D[s]==D[h[0]] for s in u)),active[h]
            victim=min(active,key=priority)
        else:
            loss=Counter()
            # Only an anchor uniquely achieving the best depth contributes.
            for u,w in p.items():
                pairs=sorted(((potential(u,h),h) for h in active),reverse=True)
                (best,h)=pairs[0]
                loss[h]+=w*(best-(pairs[1][0] if len(pairs)>1 else 0))
            victim=min(active,key=lambda h:(loss[h]/max(1,freed(h,active)),active[h]))
        n-=freed(victim,active)
        del active[victim]
        dropped+=1
    return active,n,dropped

def trial(stream,B,mode,fore):
    freq,trans,start=fore
    K={}
    total=hits=evictions=refused=peak=0
    for t,names in enumerate(stream):
        ranked=tuple(sorted(names,key=lambda s:(-freq[s],s)))
        p=trans.get(names,start)
        mass=sum(p.values())
        options=[]
        for x in permutations(ranked):
            m=match(x,K)
            if mode in ('joint','forecast_only'):
                new,n,dropped=prune(x,K,t,B,p,'value')
                gain=future_value(new,p)/mass if mode=='joint' else 0
            else:
                new,n,dropped=prune(x,K,t,B,p,mode)
                gain=0
            options.append((m-size(x)+gain,m,x,new,n,dropped))
        _,m,x,K,n,dropped=max(options,key=lambda a:a[:2])
        assert n==volume(K) and n<=B and m<=size(x)
        total+=size(x)
        hits+=m
        peak=max(peak,n)
        evictions+=dropped
        refused+=int(x not in K)
    return dict(input_n=total,hit=hits,miss=total-hits,hit_rate=hits/total,peak=peak,
                anchors_removed=evictions,admissions_rejected=refused)
def main():
    f=forecasts()
    for seed in SEEDS:
        folder=OUT/str(seed)
        rows=list(lines(folder/'retrieval.jsonl'))
        assert len({r['id'] for r in rows})==500
        stream=[tuple(sorted(row['soft'])) for row in rows]
        results={}
        for B in [16384,32768,65536]:
            results[B]={mode:trial(stream,B,mode,f) for mode in ['lru','domain','forecast_only','joint']}
            print(seed,B,{k:v['miss'] for k,v in results[B].items()},flush=True)
        write(folder/'radix.json',results)
if __name__=='__main__':main()
