"""Compare append-on-discovery against matched active menus on held-out logs."""
from __future__ import annotations
import argparse
import torch
import numpy as np
from integrated_data import archive,decision,steps,episodes,DOMAINS
from integrated_replay import OUT,KEY,MEASURES,COL,Menu,routing,Transcript,Book,CAP,RESERVE
from integrated_ledger import Ledger,LEDGERS,split_history
from data import write

EXTRA=("declared","added","rebased","transient_history","incremental_defs")
COLUMNS=MEASURES+EXTRA

def run(d,phase):
    known=phase=="calls"
    specs={k:v for k,v in LEDGERS.items() if not (known and k=="ledgerhard")}
    es=episodes(d)
    ds=archive(d)
    labels=steps(d)['y']
    out={k:np.zeros((len(labels),len(COLUMNS)),dtype=np.int32) for k in specs}
    for ep in es:
        router=routing(d,ep.fold)
        books={k:Book(CAP,1,"append") for k in specs}
        ledgers={k:Ledger(d,True) for k in specs}
        prev={k:Menu() for k in specs}
        tr=Transcript()
        for i,new,private in ep.decisions():
            for m in new:tr.add(m)
            y=int(labels[i])
            call=int(y>=0)
            if known and not call:continue
            views={}
            z=decision(ds,i)
            for k,s in specs.items():
                prior=prev[k]
                m=router.choose(s.menu,z,prior)
                if s.gate=="hard" and z.call<.5 and prior.order and not known:m=prior
                focus=router.names[z.top] if s.focus and (known or z.call>=.5) and z.focus and z.top in m.order else None
                prev[k]=m
                if s.hist not in views:views[s.hist]=split_history(tr,s.hist)
                q=ledgers[k].next(tr,s,m,focus,known,views[s.hist])
                old=len(books[k].entries[0].tokens) if books[k].entries else 0
                a=books[k].place(*q.context.args(),RESERVE)
                if not q.rebased:assert a["match"]==old
                q.annotate(a)
                a.update(q.context.history)
                switched=int(prior.order!=m.order and bool(prior.order))
                route=int(z.call>=.5)
                hit=int(y in q.active)
                a.update(width=len(q.active),count=1,calls=call,mode_ok=int(call==route),
                         call_selected=call*route,dispatch=route,missed=call*(1-route),
                         false_calls=(1-call)*route,hit=hit,end_to_end=hit*route,
                         probe_call=int(z.top==y),switch=switched,fresh_history=a["history"]-a["history_hit"],
                         on_switch=switched*a["fresh"],on_switch_hit=switched*a["static_hit"],
                         switch_static=switched*a["static"],lost_history=switched*(a["history"]-a["history_hit"]))
                if s.gate=="none":
                    for field in ("mode_ok","call_selected","dispatch","missed","false_calls","end_to_end","probe_call"):a[field]=0
                out[k][i,:]=[a.get(field,0) for field in COLUMNS]
        if ep.ordinal%150==0:print(d,phase,ep.ordinal,len(es),flush=True)
    for k,s in specs.items():
        assert int(out[k][:,COLUMNS.index("added")].sum())<=len(es)*len(router.names)
    with np.load(KEY/phase/(d+".npz")) as baseline:
        for k,s in specs.items():
            if s.union:continue
            b=baseline["hard" if s.gate=="hard" else s.menu]
            for f in ("count","calls","hit","width","switch","end_to_end"):
                np.testing.assert_array_equal(out[k][:,COL[f]],b[:,COL[f]])
            if s.hist=="exact":
                np.testing.assert_array_equal(out[k][:,COL["history"]],b[:,COL["history"]])
                match=out[k][:,COLUMNS.index("rebased")]==0
                if "ledger" in k:
                    assert np.all((out[k][:,COL['history_hit']]==baseline['full'][:,COL['history_hit']])|~match)
    data={k:dict(zip(COLUMNS,map(int,b.sum(0)))) for k,b in out.items()}
    p=OUT/"ledger"/phase/(d+".npz")
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        with np.load(p) as old:
            for k in out:np.testing.assert_array_equal(out[k],old[k])
    else:np.savez_compressed(p,**out,columns=np.asarray(COLUMNS))
    write(p.with_suffix(".json"),dict(d=d,phase=phase,arms=data))
    for k,a in data.items():
        print(d,phase,k,a["count"],a["hit"],a["end_to_end"],
              *[round(a[j]/max(a["count"],1),1) for j in ("width","declared","fresh_static","fresh_history","temporary","fresh")],
              a["rebased"],flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--phase",nargs="+",default=["calls","all"],choices=["calls","all"])
    p.add_argument("--domains",nargs="+",default=list(DOMAINS))
    a=p.parse_args()
    for phase in a.phase:
        for d in a.domains:run(d,phase)
