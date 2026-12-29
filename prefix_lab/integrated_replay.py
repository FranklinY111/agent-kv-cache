"""Prefix and history decomposition on all held-out original τ-bench trajectories.

Two schedules: only reference call positions (diagnostic), and every assistant
position (including false dispatch and skipped calls). Decisions never read future text.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from time import perf_counter as clock
import argparse
import json
from collections import Counter
import numpy as np
import torch
from integrated_plan import LATENT,ROOT,OUT,DOMAINS,Menu,routing,read
from integrated_history import Transcript,layout,GEN,CAP,RESERVE,suffix,action_of
from integrated_kv import Book,lcp,Capacity
from integrated_agent import ARMS,display
from integrated_data import episodes,archive,decision,steps
from data import write

OLD=dict(partition="partition_6",scoped="scoped_auto",balanced="subagent_balanced",
         flat="subagent_flat_order",compact="subagent_compact",expanded="subagent_conformal_guard")
CALL=("full","fullstatic","fullcold","partition","scoped","top3","prototype","conformal","compact","expanded",
      "balanced","flat","single","static","cold","mask","late","window","anchors","checkpoint")
ALL=("full","fullhard","balanced","hard","top3","prototype","scoped","expanded","mask","late",
     "static","single","window","anchors","checkpoint")
MEASURES=("count","calls","mode_ok","call_selected","dispatch","missed","false_calls",
        "hit","end_to_end","width","switch","legacy","static","temporary","dynamic_tools",
        "total","match","fresh","static_hit","history","history_hit","fresh_static",
        "fresh_history","history_raw","compressed","omitted","stored","peak","reentry",
        "reentry_hit","fork","evictions","on_switch","on_switch_hit","switch_static",
        "lost_history","on_return","return_history","return_hits","probe_call","overflow")
COL={k:i for i,k in enumerate(MEASURES)}
KEY=OUT/"replay"

@lru_cache(maxsize=8192)
def legacy_ids(domain,order):
    tb=routing(domain,0).T
    return tuple(tb["root_ids"]+[x for t in order for x in tb["tool_ids"][t]]+tb["close_ids"])

@lru_cache(maxsize=32768)
def legacy(domain,prev,order):
    if prev==order:return 0
    ids=legacy_ids(domain,order)
    return len(ids)-(lcp(legacy_ids(domain,prev),ids) if prev else 0)

def reference(d,arrays):
    prev=read(LATENT/"subagent"/(d+".json"))
    refs=prev["backends"]["stream_fusion"]["arms"]
    out={}
    for name in list(OLD)+["prototype"]:
        a=arrays[name]
        c=Counter(dict(zip(MEASURES,list(map(int,a.sum(0))))))
        ref=refs[OLD[name]] if name in OLD else prev["prototype_routing"]["subagent_balanced"]
        calls=c['calls']
        ref_hits=round(ref['coverage']*calls)
        delta=dict(hits=c["hit"]-ref_hits)
        if name!="prototype":
            delta["tokens"]=c["legacy"]-round(ref["fresh_per_call"]*calls)
            delta["width"]=c["width"]-round(ref["mean_width"]*calls)
            delta["switches"]=c["switch"]-ref["switches"]
        out[name]=dict(ref_hits=ref_hits,observed=c["hit"],delta=delta)
    return out

def replay(d,known):
    t=clock()
    spec=CALL if known else ALL
    ds=archive(d)
    y=steps(d)['y']
    es=episodes(d)
    rows={tag:np.zeros((len(y),len(COL)),dtype=np.int32) for tag in spec}
    for e in es:
        r=routing(d,e.fold)
        tr=Transcript()
        books={k:Book(CAP,4,ARMS[k].kv) for k in spec}
        prev={k:Menu() for k in spec}
        observed={k:set() for k in spec}
        for i,new,truth in e.decisions():
            for m in new:tr.add(m)
            iscall=int(y[i]>=0)
            if known and not iscall:continue
            z=decision(ds,i)
            histories={}
            choices={}
            for k in spec:
                s=ARMS[k]
                prior=prev[k]
                key=(s.menu,prior)
                if key not in choices:choices[key]=r.choose(s.menu,z,prior)
                m=choices[key]
                if s.gate=="hard" and not known and z.call<.5 and prior.order:m=prior
                if k=="flat":
                    assert prev["balanced"].leaf==m.leaf and set(prev["balanced"].order)==set(m.order)
                prev[k]=m
                focus=r.names[z.top] if s.focus and z.focus and (known or z.call>=.5) and z.top in m.order else None
                header_key,header,tail=display(d,m.order,s.layout)
                if s.hist not in histories:
                    try:histories[s.hist]=tr.view(s.hist)
                    except OverflowError:histories[s.hist]=None
                if histories[s.hist] is None:
                    rows[k][i,COL["overflow"]]=1
                    continue
                hist,meta=histories[s.hist]
                a=len(header)
                commit=a+len(hist)
                ids=header+hist+tail+suffix(focus,known)
                try:info=books[k].place(header_key,ids,a,commit,RESERVE)
                except Capacity:
                    rows[k][i,COL["overflow"]]=1
                    continue
                changed=int(bool(prior.order) and prior.order!=m.order)
                revisit=int(changed and m.order in observed[k])
                observed[k].add(m.order)
                old=legacy(d,prior.order,m.order) if known and k in OLD else 0
                data=dict(info)
                data.update(meta)
                hit=int(iscall and y[i] in m.order)
                route=int(z.call>=.5)
                data.update(count=1,calls=iscall,mode_ok=int(route==iscall and s.gate!="none"),
                      call_selected=iscall*route,dispatch=route,missed=iscall*(1-route),
                      false_calls=(1-iscall)*route,hit=hit,end_to_end=hit*route,
                      width=len(m.order),switch=changed,legacy=old,dynamic_tools=len(tail),
                      fresh_history=len(hist)-info["history_hit"],reentry_hit=info["history_hit"]*info["reentry"],
                      evictions=len(info["drop"]),on_switch=changed*info["fresh"],
                      on_switch_hit=changed*info["static_hit"],switch_static=changed*info["static"],
                      lost_history=changed*(len(hist)-info["history_hit"]),on_return=revisit,
                      return_history=revisit*len(hist),return_hits=revisit*info["history_hit"],
                      probe_call=iscall*(z.top==y[i]),overflow=0)
                if s.gate=="none":
                    for f in ("call_selected","dispatch","missed","false_calls","end_to_end","probe_call"):data[f]=0
                assert data["fresh"]==data["fresh_static"]+data["fresh_history"]+data["temporary"]
                assert info["history_hit"]<=len(hist) and info["peak"]<=CAP
                rows[k][i,:]=[data[f] for f in MEASURES]
        if e.ordinal%100==0:print(d,known,e.ordinal,len(es),round(clock()-t,2),flush=True)
    phase="calls" if known else "all"
    p=KEY/phase/(d+".npz")
    p.parent.mkdir(parents=True,exist_ok=True)
    out={k:dict(zip(MEASURES,map(int,a.sum(0)))) for k,a in rows.items()}
    check=reference(d,rows) if known else {}
    check_data=dict(d=d,phase=phase,episodes=len(es),arms=out,reproduction=check)
    if p.exists():
        with np.load(p) as old:
            for k in rows:np.testing.assert_array_equal(old[k],rows[k])
    else:np.savez_compressed(p,**rows,columns=np.asarray(MEASURES))
    write(p.with_suffix(".json"),check_data)
    print(d,phase,"reproduction",check,flush=True)
    for k,a in out.items():
        print(d,phase,k,a["count"],a["hit"],a["end_to_end"],
              *[round(a[j]/max(a["count"],1),1) for j in ("width","fresh_static","fresh_history","temporary","fresh")],
              a["overflow"],flush=True)
    if known:
        for k,v in check.items():
            if k!="flat":assert not any(v["delta"].values()),(k,v)

if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--phase",nargs="+",default=["calls","all"],choices=["calls","all"])
    p.add_argument("--domains",nargs="+",default=list(DOMAINS))
    a=p.parse_args()
    for phase in a.phase:
        for d in a.domains:replay(d,phase=="calls")
