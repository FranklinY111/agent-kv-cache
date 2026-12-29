"""Matched, causal entry rules and exact per-call cost decomposition."""
from __future__ import annotations
import numpy as np


def indexes(plan):
    n = sum(map(len,plan['cores']))
    k = len(plan['cores'])
    owner = np.full(n,-1,int)
    visible = np.zeros((k,n),bool)
    for j,(core,order) in enumerate(zip(plan['cores'],plan['orders'])):
        owner[core] = j
        visible[j,order] = True
    assert (owner>=0).all() and visible[owner,np.arange(n)].all()
    return owner,visible


def dispatch(plan,t,policy='owner'):
    owner,vis = indexes(plan)
    dest = owner[t.top].copy()
    if policy=='owner':
        return dest
    prob = t.prob @ vis.T
    prev = -1
    if policy=='original':
        p = plan['original']
        if p['mode']=='owner_only':
            return dest
        use_cache = p['mode']=='cache_aware'
        delta = p['stay_delta']
    else:
        delta = float(policy)
        use_cache = False
    for i,(cold,a,top) in enumerate(zip(t.start,dest.copy(),t.top)):
        if cold:
            prev = -1
        if prev>=0 and vis[prev,top] and prob[i,a]-prob[i,prev]<=delta:
            dest[i] = prev
        elif use_cache:
            dest[i] = max(np.flatnonzero(vis[:,top]),
                          key=lambda x:prob[i,x]+.15*(x==a)-.02*len(plan['orders'][x])
                          -p['kv_beta']*plan['dist'][prev][x]/1000.)
        prev = int(dest[i])
    assert vis[dest,t.top].all()
    return dest


def replay(c,plan,t,policy='owner'):
    """Exact BPE between selected catalogs. Nothing after the committed history is retained."""
    k = len(plan['cores'])
    dest = dispatch(plan,t,policy)
    _,vis = indexes(plan)
    prev = np.roll(dest,1)
    prev[t.start] = -1
    dist = np.asarray(plan['dist'])
    static = dist[-1,dest]
    # Two different owners may have the exact same visible serialized path.
    # In that case the actual engine can also reuse history.
    change = (dist[prev,dest] > 0) | t.start
    switched = (~t.start) & change
    reused = static-dist[prev,dest]
    new_h = t.history - t.prior*(~change)
    qty = np.asarray([c.volume([c.sections[j] for j in row]) for row in plan['docs']])
    tool_len = np.asarray([sum(c.tool_sizes[x] for x in row) for row in plan['orders']])
    # Intersections are only a bound. Count contiguous blocks in their actual order.
    kind = np.zeros((k+1,k,4),np.int64)
    # root, business sections, tools, other/markers
    for i,x in enumerate(plan['paths']):
        for j,y in enumerate(plan['paths']):
            left = dist[-1,j]-dist[i,j]
            for u,v in zip(x,y):
                if left<=0:break
                n = min(c.size[v],left)
                col = 0 if v=='root' else 1 if v in c.sections else 2 if v in c.tools else 3
                kind[i,j,col] += n
                left -= n
                if u!=v: break
            assert left==0
    assert np.array_equal(reused,kind[prev,dest].sum(1))
    hit = vis[dest,t.y]
    a = dict(covered=hit,top1=t.top==t.y,width=vis.sum(1)[dest],
             static=static,fresh_static=dist[prev,dest],full_history=t.history,
             lost_history=switched*t.prior,fresh_history=new_h,
             prefill=dist[prev,dest]+new_h,hit_history=t.history-new_h,
             policy=qty[dest],tools=tool_len[dest],cold=t.start,
             transition=~t.start,switch=switched,owner_switch=(prev!=dest)&~t.start,
             on_switch=switched*static,on_switch_lcp=switched*reused,
             policy_switch=switched*qty[dest],policy_lcp=switched*kind[prev,dest,1],
             tool_switch=switched*tool_len[dest],tool_lcp=switched*kind[prev,dest,2],
             new_on_switch=switched*dist[prev,dest],visit=dest,
             new_docs=qty[dest]-kind[prev,dest,1],
             new_tools=tool_len[dest]-kind[prev,dest,2])
    assert all((x>=0).all() for x in a.values())
    assert np.array_equal(a['fresh_history'], (t.history-t.prior)+a['lost_history'])
    assert np.all(hit[t.y==t.top])
    return a


def avg(rows):
    return {k:float(v.mean()) for k,v in rows.items() if k!='visit'}


def quick(c,plan,t,policy='owner'):
    owner,vis = indexes(plan)
    dest = owner[t.top] if policy=='owner' else dispatch(plan,t,policy)
    prev = np.roll(dest,1)
    prev[t.start] = -1
    dist = np.asarray(plan['dist'])
    fresh = dist[prev,dest]
    static = dist[-1,dest]
    h = t.history - t.prior*(fresh==0)
    return dict(covered=float(vis[dest,t.y].mean()), width=float(vis.sum(1)[dest].mean()),
                static=float(static.mean()), fresh_static=float(fresh.mean()), prefill=float((fresh+h).mean()))
