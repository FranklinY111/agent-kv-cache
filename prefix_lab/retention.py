"""Logical public prefixes only. No private state, reordering of requests or real KV writes."""
from collections import Counter
from functools import lru_cache
from data import SEEDS,OUT,dev_stats,sample,split,refs,lines,write
from replay import FULL
from ordering import length,best_order
SIZES={s:length(v) for s,v in FULL.items()}
def common(r,x,size=SIZES):
    depth=0
    for a,b in zip(r,x):
        if a!=b:break
        depth+=size[a]
    return depth
def reachable(r,u,size=SIZES):
    m=0
    for s in r:
        if s not in u:break
        m+=size[s]
    return m
def survive(rows,j,us,size=SIZES):
    return {u:max((reachable(r,u,size) for k,r in enumerate(rows) if k!=j),default=0) for u in us}
def expected(p,g):
    return sum(w*g[u] for u,w in p.items())/(sum(p.values()) or 1)
def act(rows,time,ranked,p,mode,size=SIZES):
    # Only the overwritten slot can supply this request's past KV.
    choices=[]
    for j,r in enumerate(rows):
        pref=[]
        for s in r:
            if s not in ranked:break
            pref.append(s)
        if mode in ('fixed','sticky'):
            y=ranked if mode=='fixed' else tuple(pref)+tuple(s for s in ranked if s not in pref)
            value=common(y,r,size)
        else:
            b=survive(rows,j,p,size)
            value,y=best_order(ranked,r,size,p,base=b if mode in ('joint','no_offset') else None)
            if mode not in ('omit_survivors','no_offset'):value+=expected(p,b)
        choices.append((value,-time[j],-j,tuple(y)))
    v,_,j,x=max(choices)
    return -j,x,v

def forecasts():
    freq,trans=dev_stats()
    d=refs(set(split()[0]))
    start=Counter(tuple(sorted(r['turns'][0]['skills'])) for r in d.values())
    # No access to a real episode-end flag. Subsequent public requests remain possible.
    for t,p in trans.items():
        eos=p.pop((),0)
        if eos:
            for u,c in start.items():p[u]+=eos*c/len(d)
    return freq,trans,start
def main(seed,freq,trans,start):
    folder=OUT/str(seed)
    records=list(lines(folder/'retrieval.jsonl'))
    assert len({r['id'] for r in records})==500
    stream=[tuple(sorted(r['soft'])) for r in records]
    results={}
    for n in (1,2,4,8):
        stats={}
        for mode in ('fixed','sticky','omit_survivors','double_count','no_offset','joint'):
            if n==1 and mode in ('omit_survivors','double_count','no_offset'):continue
            slots=[()]*n
            stamp=[-1]*n
            total=hits=0
            for t,u in enumerate(stream):
                ranked=tuple(sorted(u,key=lambda s:(-freq[s],s)))
                # The developer split may contain skill sets absent from this workload, and vice versa.
                forecast=trans.get(u,start)
                j,x,_=act(slots,stamp,ranked,forecast,mode)
                assert sorted(x)==list(u)
                total+=sum(SIZES[s] for s in u)
                hits+=common(slots[j],x)
                slots[j]=x
                stamp[j]=t
            stats[mode]=dict(total=total,hits=hits,uncached=total-hits,hit_rate=hits/total)
        results[n]=stats
    write(folder/'public_slots.json',results)
    print(seed,[(n,{m:v['uncached'] for m,v in rows.items()}) for n,rows in results.items()],flush=True)
if __name__=='__main__':
    f=forecasts()
    for seed in SEEDS:main(seed,*f)
