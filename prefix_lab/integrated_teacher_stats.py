"""Analyze paired real teacher calls. Request equality and output equality are separate tests."""
from __future__ import annotations
import csv
import json
import hashlib
import itertools
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import numpy as np

from integrated_stats import Bootstrap,describe,paired
from integrated_text import read,RESULTS,ANALYSIS,label
from integrated_live_stats import write,WRITES
from integrated_offline_stats import PAIRS as OFFLINE_PAIRS

PAIRS=OFFLINE_PAIRS+[("balanced","hint"),("hint","full"),("balanced","direct"),("expanded","full"),
    ("ledgerquiet","ledger"),("ledger","hint"),("ledgerwide","full"),("ledger3","full"),
    ("ledgeronce","full"),("ledgerturn","full"),("union","full"),
    ("hidden","generated"),("fusion","generated"),("fusion3","generated3"),("lexical","generated"),
    ("hidden","lexical"),("fusion","lexical"),("fusion3","lexical3"),("fusion","hidden"),
    ("balanced","nofocus"),("nofocus","fusion"),("policy","balanced"),
    ("sharedreg","ledger"),("sharedreg","full"),("sharedreg","balanced"),("sharedreg3","ledger3"),
    ("sharedreg3","full"),("sharedreg3","sharedreg"),("sharedfull","full"),("sharedfull","hint"),
    ("sharedsig","full"),("sharedregpure","sharedreg"),("sharedsig","sharedsignone"),
    ("sharedsigall","sharedsignone"),("sharedall","full"),("sharedsignone","full"),("sharedsig","sharedfull")]
MUST_MATCH={"static","single","balanced"}
MENU_MATCH={"static","single","balanced","flat","nofocus","policy","anchors","checkpoint","window","late",
            "mask","ledger","ledgerquiet","ledgeronce","ledgerturn","ledgercheck","union"}
TIMES=("ttft_ms","first_ms","route_ms","prefill_ms","cache_ms","decode_ms","render_ms","head_ms","probe_gpu_ms",
       "ingest_ms","post_ms","plan_ms","infer_ms","agent_ms","interval_ms")
TOKENS=("fresh","total","history","history_hit","temporary","static","static_hit","fresh_static","generated",
        "probe_n","plan_generated","plan_fresh","reentry","fork","omitted","compressed","exhausted","empty","stored")
CORE=("covered","name_ok","exact","valid","suggested")
def state_monitor(base):
    p=base/"hardware.jsonl"
    entries=[json.loads(x)["hardware"] for x in p.read_bytes().splitlines()] if p.exists() else []
    vals=lambda f:[float(r[f]) for r in entries if f in r and r[f].replace(".","").isdigit()]
    return dict(samples=len(entries),temperature=describe(vals("temperature.gpu")),power=describe(vals("power.draw")),
                mhz=describe(vals("clocks.current.graphics")),thermal=sum(r.get("clocks_event_reasons.sw_thermal_slowdown")=="Active" for r in entries))

def load_rows(name,partial=False):
    base=RESULTS/"teacher"/name
    contract=read(base/"plan.json")
    arms=sorted(contract["arms"])
    rows=defaultdict(dict)
    for line in (base/"episodes.jsonl").read_bytes().splitlines():
        if partial and not line.endswith(b"}"):continue
        item=json.loads(line)
        key=(item["domain"],item["task"],item["trial"])
        assert item["arm"] in arms and item["arm"] not in rows[key]
        rows[key][item["arm"]]=item
    if not partial:assert sum(len(v) for v in rows.values())==contract["jobs"]
    aligned={k:v for k,v in rows.items() if set(v)==set(arms)}
    if not partial:
        assert set(aligned)==set(rows)
        goals=read(RESULTS/"environment.json")["domains"]
        assert set(aligned)=={(d,i,t) for d in goals for i in range(goals[d]["tasks"]) for t in contract["trials"]}
    if not aligned:raise ValueError("No fully paired tasks")
    return aligned,contract

def events(record):
    return [x for x in record["rows"] if x["known"]]

def validate(record,s,meta):
    d,task=record['domain'],record['task']
    assert record["fold"]==meta["fold"] and record["user_cluster"]==meta["user"]
    assert record["steps"]==len(record["rows"]) and record["calls"]==len(events(record))
    idx=np.flatnonzero(s["episode"]==record["episode"]).tolist()
    assert idx==[a["index"] for a in record["rows"]]
    assert abs(sum(r["agent_ms"] for r in record["rows"])-record["agent_ms"])<.02
    for a in record["rows"]:
        y=int(s["y"][a["index"]])
        assert bool(a["known"])==(y>=0)
        if not a["known"]:continue
        order=a.get("active",a["order"])
        assert y==a["gold"] and a["covered"]==(y in order)
        assert bool(a["name_ok"])==(a["action"]==s["names"][y])
        assert not a["valid"] or s['names'].tolist().index(a["action"]) in order
        assert not a["exact"] or a["name_ok"] and a["covered"]
        assert a["fresh"]==a["total"]-a["match"]
        assert a["history"]+a["static"]+a["temporary"]==a["total"]
        assert 0<=a["history_hit"]<=a["history"]
        assert 0<=a["static_hit"]<=a["static"]
        assert 0<=a["match"]-a["static_hit"]-a["history_hit"]<=a["temporary"]
        assert a["peak"]<=16384 and a["stored"]<=16384
        assert a["ttft_ms"]<=a["agent_ms"]+.2

def sum_episode(item,names):
    calls=events(item)
    c=Counter()
    c["tasks"]=1
    c["calls"]=len(calls)
    c["wall"]=item["wall_ms"]
    c["all_agent"]=item["agent_ms"]
    c["decisions"]=item["steps"]
    for a in item["rows"]:
        c["route_all"]+=a.get("route_ms",0.) if a["known"] else a.get("agent_ms",0.)-a.get("ingest_ms",0.)
        c["probe_all"]+=a.get("probe_n",0)
    prev=None
    clean=item["task"] not in (33,34) or item["domain"]!="retail"
    for i,a in enumerate(calls):
        for k in (*TOKENS,*CORE,*TIMES):c[k]+=a.get(k,0)
        active=a.get("active",a["order"])
        order=a['order']
        c["width"]+=len(active)
        c["declared"]+=a.get("declared",len(names) if item["arm"]=="mask" else len(order))
        c["switch"]+=int(prev is not None and order!=prev)
        prev=order
        c["warm"]+=int(i>0)
        c["start"]+=int(i==0)
        c["first_ttft"]+=a["ttft_ms"]*int(i==0)
        c["warm_ttft"]+=a["ttft_ms"]*int(i>0)
        c["temporary_hits"]+=a["match"]-a["history_hit"]-a["static_hit"]
        c["writes"]+=int(names[a["gold"]] in WRITES)
        c["exact_write"]+=int(names[a["gold"]] in WRITES and a['exact'])
        c["reference_stable"]+=int(clean)
        c["exact_stable"]+=int(clean and a["exact"])
        c["duplicated_candidates"]+=int(a.get("plan_duplicates",0)>0)
        c["focus"]+=int(bool(a.get("focus")))
        c["downstream_losses"]+=int(a.get('suggested',False) and not a['name_ok'])
        c["downstream_gains"]+=int(not a.get('suggested',False) and a['name_ok'])
        c["clause_cut"]+=int("sections" in a and len(a["sections"])<a["section_count"])
    c["all_new"]=c["fresh"]+c["probe_all"]+c["plan_fresh"]
    return c

def compare_inputs(rows,keys,ar,br):
    counts=Counter()
    for key in keys:
        a,b=[events(rows[key][k]) for k in (ar,br)]
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert x["index"]==y["index"] and x["gold"]==y["gold"]
            counts["calls"]+=1
            counts["identical_ids"]+=int(x["input_hash"]==y["input_hash"])
            counts["same_leaf"]+=int(x["leaf"]==y["leaf"])
            counts["same_active_set"]+=int(set(x.get("active",x["order"]))==set(y.get("active",y["order"])))
            counts["same_order_set"]+=int(set(x["order"])==set(y["order"]))
            counts["same_output"]+=int(x["output_hash"]==y["output_hash"])
            counts["same_name"]+=int(x["action"]==y["action"])
            counts["exact_gain"]+=int(x["exact"] and not y["exact"])
            counts["exact_loss"]+=int(y["exact"] and not x["exact"])
            if x["input_hash"]==y["input_hash"]:
                counts["output_changed_same_ids"]+=int(x["output_hash"]!=y["output_hash"])
                counts["same_prompt_a_ms"]+=x["ttft_ms"]
                counts["same_prompt_b_ms"]+=y["ttft_ms"]
    return counts

def analyze(name,partial=False):
    rows,plan=load_rows(name,partial)
    counts=read(RESULTS/"environment.json")["domains"]
    sources={}
    for d in counts:
        with np.load(RESULTS.parent/"scoped"/d/"steps.npz") as f:sources[d]=dict(f)
    for (d,i,t),record in rows.items():
        for a,item in record.items():validate(item,sources[d],counts[d]['records'][i])
    out=dict(run=name,jobs=plan["jobs"],trials=plan["trials"],hardware=state_monitor(RESULTS/"teacher"/name),
             plan=hashlib.sha256((RESULTS/"teacher"/name/"plan.json").read_bytes()).hexdigest(),supports={})
    csvrows=[]
    for scope in ("both","retail","airline"):
        keys=[k for k in sorted(rows) if scope=="both" or k[0]==scope]
        if not keys:continue
        arms=list(plan["arms"])
        boot=Bootstrap([(d,counts[d]["records"][i]["user"]) for d,i,t in keys])
        metrics={}
        group=dict(tasks=len(keys),clusters=boot.count,arms={})
        for arm in arms:
            logs=[rows[k][arm] for k in keys]
            values=[sum_episode(z,sources[z["domain"]]["names"]) for z in logs]
            if scope=="both":
                csvrows.extend(dict(domain=t[0],task=t[1],trial=t[2],arm=arm,
                       user=counts[t[0]]["records"][t[1]]["user"],**v) for t,v in zip(keys,values))
            x=lambda key:np.array([z[key] for z in values],dtype=float)
            a={j:boot.fit(x(j),x("calls")) for j in (*TIMES,*TOKENS,"route_all","width","declared","all_new","probe_all","all_agent")}
            for k in CORE:a[k]=boot.fit(x(k),x("calls"),100.)
            for k,k1,k2 in (("reuse","history_hit","history"),("static_reuse","static_hit","static"),
                      ("write_exact","exact_write","writes"),("stable_exact","exact_stable","reference_stable"),
                      ("given_cover","name_ok","covered")):
                a[k]=boot.fit(x(k1),x(k2),100.)
            a["warm_ttft"]=boot.fit(x("warm_ttft"),x("warm"))
            a["cold_ttft"]=boot.fit(x("first_ttft"),x("start"))
            a["total_task"]=boot.fit(x("all_agent"))
            metrics[arm]=a
            totals={j:sum(v[j] for v in values) for j in sorted(set().union(*(set(v) for v in values)))}
            group["arms"][arm]=dict(metrics={k:v.as_json() for k,v in a.items()},totals=totals,
                                   ttft_dist=describe([q["ttft_ms"] for item in logs for q in events(item)]),
                                   agent_dist=describe(x("all_agent")))
            print(scope,arm,totals["calls"],totals["covered"],totals["name_ok"],totals["exact"],
                 *[round(a[j].mean,2) for j in ("fresh","all_new","ttft_ms","agent_ms","all_agent")],flush=True)
        pairs=paired(metrics,PAIRS,("ttft_ms","prefill_ms","agent_ms","all_agent","total_task","fresh",
                  "all_new","total","generated","warm_ttft","cold_ttft"),("exact","covered","name_ok","write_exact",
                  "stable_exact","reuse","width"))
        for a,b in PAIRS:
            if a in arms and b in arms:
                pairs[a+"__"+b]["controls"]=compare_inputs(rows,keys,a,b)
        group["pairs"]=pairs
        if "balanced" in arms:
            group["layout_checks"]={k:compare_inputs(rows,keys,k,"balanced") for k in sorted(set(arms)&MENU_MATCH)
                       if k!="balanced"}
        out["supports"][scope]=group
    if not partial:
        assert out["supports"]["both"]["arms"][next(iter(plan["arms"]))]["totals"]["calls"]==1076*len(plan["trials"])
        write(ANALYSIS/("teacher_"+name+".json"),out)
        with (ANALYSIS/("teacher_"+name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,list(dict.fromkeys(k for row in csvrows for k in row)),restval=0)
            writer.writeheader()
            writer.writerows(csvrows)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    analyze(a.name,a.partial)
