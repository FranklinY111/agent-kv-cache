"""Analyze exact tokenizer replays and account for the probe stream separately."""
from __future__ import annotations
from pathlib import Path
import json
import csv
import numpy as np
from integrated_data import episodes,steps,archive,DOMAINS,OUT,encode,NEXT,ROOT_TEXT,message
from integrated_stats import Bootstrap,describe,paired
from data import write

DEST=OUT/"analysis"
PAIRS=[("balanced","flat"),("balanced","single"),("balanced","static"),("balanced","full"),
       ("balanced","top3"),("balanced","partition"),("balanced","scoped"),("balanced","prototype"),
       ("mask","full"),("late","balanced"),("anchors","balanced"),("checkpoint","balanced"),
       ("window","balanced"),("ledger","balanced"),("ledger","full"),("ledger","mask"),
       ("ledger","late"),("ledger","ledgerquiet"),("ledger3","top3"),("ledger3","ledger"),
       ("ledgeronce","ledger"),("ledgeronce","fullonce"),("ledgerturn","ledger"),("ledgercheck","ledger"),
       ("ledgerwide","expanded"),("ledgerwide","ledger"),("union","ledger"),("hard","fullhard"),
       ("ledgerhard","hard"),("ledgerhard","fullhard"),("fullonce","full")]

def count_probe(d):
    s=steps(d)
    tokens=np.zeros(len(s["y"]),dtype=np.int32)
    for e in episodes(d):
        for i,new,_ in e.decisions():
            tokens[i]=(len(encode(ROOT_TEXT)) if i==e.start else 0)+sum(len(message(m)) for m in new)+len(encode(NEXT))
    return tokens

def load(d,phase):
    blocks={}
    for branch in ("replay","ledger"):
        with np.load(OUT/branch/phase/(d+".npz")) as a:
            columns=a["columns"].tolist()
            for key in a.files:
                if key=="columns":continue
                arr=a[key]
                blocks[key]={k:arr[:,j] for j,k in enumerate(columns)}
    return blocks

def ratio(x,y):
    return float(x/y) if y else None

def report(phase,domains,parts,probes):
    support="both" if len(domains)>1 else domains[0]
    users=[(d,int(u)) for d in domains for u in steps(d)["user"]]
    labels=np.concatenate([steps(d)['y'] for d in domains])
    probe=np.concatenate([probes[d] for d in domains])
    allcalls=np.asarray(labels>=0,dtype=np.int32)
    schedule=allcalls if phase=="calls" else np.ones_like(allcalls)
    boot=Bootstrap(users)
    fit={}
    detail={}
    base_fresh_h=np.concatenate([parts[d]["full"]["fresh_history"] for d in domains])
    for k in parts[domains[0]]:
        x={col:np.concatenate([parts[d][k][col] for d in domains]) for col in parts[domains[0]][k]}
        assert not x["overflow"].sum()
        np.testing.assert_array_equal(x["count"],schedule)
        np.testing.assert_array_equal(x["calls"],allcalls)
        no_router=k in ("full","fullcold","fullstatic","fullonce","fullturn")
        route=np.zeros_like(probe) if no_router else probe
        x["probe_tokens"]=route
        x["whole"]=route+x["fresh"]
        assert np.array_equal(x["total"],x["static"]+x["history"]+x["temporary"])
        assert np.array_equal(x["fresh"],x["fresh_history"]+x["fresh_static"]+x["temporary"])
        metrics={c:boot.fit(x[c],schedule) for c in ("fresh","fresh_static","fresh_history","temporary","history",
                    "static","total","width","whole","probe_tokens","stored","history_hit","static_hit")}
        metrics["coverage"]=boot.fit(x["hit"],allcalls,100)
        if not no_router:
            metrics["joint"]=boot.fit(x["end_to_end"],allcalls,100)
            metrics["conditional"]=boot.fit(x["end_to_end"],x["call_selected"],100)
        metrics["history_reuse"]=boot.fit(x["history_hit"],x["history"],100)
        metrics["static_reuse"]=boot.fit(x["static_hit"],x["static"],100)
        if "declared" in x:
            metrics["declared"]=boot.fit(x["declared"],schedule)
        if k not in ("window","anchors","checkpoint","fullonce","fullturn","ledgeronce","ledgerturn","ledgercheck"):
            metrics["extra_history"]=boot.fit(x["fresh_history"]-base_fresh_h,schedule)
        fit[k]=metrics
        totals={f:int(v.sum()) for f,v in x.items()}
        detail[k]=dict(metrics={j:v.as_json() for j,v in metrics.items()},totals=totals,
                       distribution=describe(x["fresh"][schedule>0]),peak_cells=int(x["peak"].max()))
    z={d:archive(d) for d in domains}
    g=np.concatenate([z[d]["call"]>=.5 for d in domains])
    ref=detail["balanced"]["totals"]
    y=np.asarray(allcalls,dtype=bool)
    mode=dict(tp=int((y&g).sum()),tn=int((~y&~g).sum()),fp=int((~y&g).sum()),fn=int((y&~g).sum()),
              recall_pct=boot.fit((y&g),y,100).as_json(),specificity_pct=boot.fit((~y&~g),~y,100).as_json(),
              gold_calls=int(y.sum()),missed_group_after_dispatch=ref["call_selected"]-ref["end_to_end"])
    pairs=paired(fit,PAIRS,("fresh","whole","fresh_static","fresh_history","total","stored"),
                 ("coverage","joint","history_reuse","static_reuse","width"))
    result=dict(phase=phase,domains=domains,clusters=boot.count,rows=len(users),requests=int(schedule.sum()),
                calls=int(y.sum()),mode=mode,arms=detail,pairs=pairs)
    write(DEST/("offline_"+phase+"_"+support+".json"),result)
    print(phase,support,mode["tp"],mode["fn"],mode["missed_group_after_dispatch"],flush=True)
    for k in ("full","balanced","flat","single","ledger","ledger3","ledgeronce","union"):
        if k not in fit:continue
        print(k,*[round(fit[k][j].mean,2) for j in ("coverage","fresh","whole","total")],flush=True)
    return result

def main():
    DEST.mkdir(exist_ok=True,parents=True)
    probes={d:count_probe(d) for d in DOMAINS}
    rows=[]
    for phase in ("calls","all"):
        parts={d:load(d,phase) for d in DOMAINS}
        for ds in (["retail"],["airline"],list(DOMAINS)):
            summary=report(phase,ds,parts,probes)
            for k,record in summary["arms"].items():
                row=dict(phase=phase,domain="+".join(ds),arm=k,requests=summary["requests"],calls=summary["calls"])
                for m,s in record["metrics"].items():
                    if s:
                        row.update({m:s["value"],m+"_low":s["lo"],m+"_high":s["hi"]})
                rows.append(row)
    with (DEST/"offline.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(j for a in rows for j in a)))
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":main()
