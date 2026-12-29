"""Independent task-level accounting. Closed-loop rewards always use the benchmark response."""
from __future__ import annotations
import argparse
from collections import defaultdict,Counter
import csv
import hashlib
from itertools import groupby
from math import comb
import json
from pathlib import Path
import numpy as np
from integrated_stats import Bootstrap,describe,paired
from integrated_text import RESULTS,ANALYSIS,read,LABELS,label,fmt,ci

WRITES={"cancel_pending_order","exchange_delivered_order_items","modify_pending_order_address",
        "modify_pending_order_items","modify_pending_order_payment","modify_user_address","return_delivered_order_items",
        "book_reservation","cancel_reservation","send_certificate","update_reservation_baggages",
        "update_reservation_flights","update_reservation_passengers"}
AUTH={"find_user_id_by_email","find_user_id_by_name_zip"}
PAIRS=[("balanced","full"),("hard","fullhard"),("fullhard","full"),("hard","balanced"),
       ("top3","balanced"),("scoped","balanced"),("expanded","balanced"),
       ("ledger","balanced"),("ledger","full"),("ledgerhard","hard"),("ledgerhard","fullhard"),
       ("ledger3","top3"),("ledgeronce","ledger"),("union","ledger"),("ledgerwide","ledger"),
       ("sharedreg","ledger"),("sharedreg","balanced"),("sharedreg","full"),("sharedreg3","sharedreg"),
       ("sharedfull","full"),("sharedsig","full"),("sharedsignone","full"),("sharedsig","sharedsignone"),
       ("sharedreghard","fullhard"),("sharedsighard","fullhard"),("sharedsighard","sharedsig")]

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")

def task_stats(row,info):
    y=row["reward"]
    assert y in (0.,1.) and row["steps"]==len(row["rows"])<=30
    assert row["fold"]==info["fold"]
    timed=[x for x in row["rows"] if not x.get("deterministic") and not x.get("empty") and "ttft_ms" in x]
    if row["end"] in ("max_steps","overflow","invalid","env_error"):assert not y
    if row["end"]=="max_steps":assert row["steps"]==30
    result=Counter()
    actions=[]
    patterns=[]
    auth=False
    previous=None
    for a in row["rows"]:
        n=a["action"]
        if a.get("args_hash"):
            key=(n,a['args_hash'])
            actions.append(key)
            patterns.append((key,a['receipt_hash']))
        if n in AUTH and not a.get('error'):auth=True
        if n in WRITES:
            result["writes"]+=1
            result["successful_api_writes"]+=int(not a["error"])
            result["no_lookup_write"]+=int(row["domain"]=="retail" and not auth)
            if row["arm"].endswith(("+guard","+approval")):
                assert a.get("commit") and previous and a["commit"]==previous["preview"]
                assert previous["action"]=="respond" and a["version"]==previous["version"]
                assert not a["precheck"]
                result["confirmed"]+=1
        if "preview" in a:result["previews"]+=1
        if "blocked" in a:result["blocked"]+=1
        if n and n!="respond":result["calls"]+=1
        if n=="respond":result["replies"]+=1
        if a.get("generated") is not None and not a.get('deterministic'):
            assert a["fresh"]+a["match"]==a["total"]
            assert 0<=a["history_hit"]<=a["history"]
            assert 0<=a["static_hit"]<=a["static"]
            assert a["peak"]<=16384 and a["stored"]<=16384
            assert a["total"]==a["static"]+a["history"]+a["temporary"]
            # On a shortened/slid conversation the old assistant role boundary can
            # also match the first few tokens of the current temporary tail.
            tail_hit=a["match"]-a["static_hit"]-a["history_hit"]
            assert 0<=tail_hit<=a["temporary"]
            assert a["fresh_static"]+a["history"]-a["history_hit"]+a["temporary"]-tail_hit==a["fresh"]
            result["temporary_hits"]+=tail_hit
            assert 0<a["first_ms"]<=a["ttft_ms"]+.1 and a["ttft_ms"]<=a["agent_ms"]+.1
            result["llm_steps"]+=1
            for col in ("fresh","probe_n","history","history_hit","static","static_hit","fresh_static","total",
                    "generated","exhausted","empty","prefill_ms","cache_ms","route_ms","decode_ms","ingest_ms",
                    "post_ms","probe_gpu_ms","head_ms","rebased","note_tokens","compressed","omitted","reentry"):
                result[col]+=a.get(col,0)
        previous=a
    assert row["errors"]==sum(bool(x.get("error")) for x in row["rows"])
    assert abs(row["wall_ms"]-row["user_ms"]-row["agent_ms"]-row["other_ms"])<1e-4
    user=row["user"]
    assert row["first_user"]==user[0]["hash"] and len(user)==1+result["replies"]
    result["duplicated"]=len(actions)-len(set(actions))
    result["same_io"]=len(patterns)-len(set(patterns))
    result["repeat_task"]=int(result["duplicated"]>0)
    result["loop_task"]=int(result["same_io"]>0)
    result["streak3"]=int(any(len(list(g))>=3 for _,g in groupby(actions)))
    result["repeat_user"]=len(user)-len({a["hash"] for a in user})
    result["customer_limit"]=sum(int(a["exhausted"]) for a in user)
    result["customer_empty"]=sum(int(a["empty"]) for a in user)
    result["user_gen"]=sum(a["generated"] for a in user)
    result["user_turns"]=len(user)
    result["new_all"]=result["fresh"]+result["probe_n"]
    result["timed"]=len(timed)
    result["ttft"]=sum(x["ttft_ms"] for x in timed)
    result["write_task"]=int(result["writes"]>0)
    result["success"]=int(y)
    result["n"]=1
    result["db_goal"]=int(info["db_change"])
    result["db_success"]=int(y and info["db_change"])
    result["output_goal"]=int(info["requires_output"])
    result["output_success"]=int(y and info["requires_output"])
    result["neither"]=int(not (info["db_change"] or info["requires_output"]))
    result["neither_success"]=int(y and result["neither"])
    result["useful_goal"]=1-result["neither"]
    result["useful_success"]=int(y and result["useful_goal"])
    for k in ("transfer","max_steps","invalid","overflow","stop","env_error"):
        result[k]=int(row["end"]==k)
    result["transfer_success"]=int(y and result["transfer"])
    result["unrequired_transfer"]=int(result["transfer"] and not info["ref_transfer"])
    result["notransfer_success"]=int(y and not result["transfer"])
    result["advances"]=int(result["successful_api_writes"]>0)
    result["api_free"]=int(not result["calls"])
    for j in ("wall_ms","agent_ms","user_ms","other_ms","errors","steps"):result[j]=row[j]
    return result

RATES={"reward":("success","n"),"db_reward":("db_success","db_goal"),"usable_reward":("useful_success","useful_goal"),
       "maxed":("max_steps","n"),"transfer_rate":("transfer","n"),"receipt_repeat_rate":("loop_task","n"),
       "streak_rate":("streak3","n"),"errors":("errors","calls"),"reuse":("history_hit","history"),
       "static_reuse":("static_hit","static"),"write_episode":("write_task","n")}
MEANS={"ttft_ms":("ttft","timed"),"wall_ms":("wall_ms","n"),"agent_ms":("agent_ms","n"),
     "user_ms":("user_ms","n"),"other_ms":("other_ms","n"),"steps":("steps","n"),
     "prompt_new":("fresh","llm_steps"),"whole":("new_all","llm_steps"),"tokens":("total","llm_steps"),
     "agent_step":("agent_ms","llm_steps"),"prefill_ms":("prefill_ms","llm_steps"),
     "route_ms":("route_ms","llm_steps"),"decode_ms":("decode_ms","llm_steps"),
     "generated":("generated","llm_steps"),"total_agent_tokens":("generated","n")}
def alignment(names,partial):
    meta=read(RESULTS/"environment.json")["domains"]
    scores={(d,t["task"]):t for d in meta for t in meta[d]["records"]}
    arms=defaultdict(dict)
    first=defaultdict(set)
    keys=set()
    plans={}
    for name in names:
        base=RESULTS/"live"/name
        plan=read(base/"plan.json")
        plans[name]=plan
        assert plan["arguments"]["split"]=="test"
        assert plan["customer_temp"]==.5 and plan["customer_limit"]==192 and plan["max_steps"]==30
        count=0
        for line in (base/"episodes.jsonl").read_bytes().splitlines():
            if partial and not line.endswith(b"}"):continue
            r=json.loads(line)
            key=(r["domain"],r["task"],r["trial"])
            assert key not in arms[r["arm"]]
            arms[r["arm"]][key]=r
            keys.add(key)
            first[key].add(r["first_user"])
            count+=1
        if not partial and count!=plan["jobs"]:raise ValueError(f"Incomplete {name}, {count}/{plan['jobs']}")
    requested=set(k for v in plans.values() for k in v["arguments"]["arms"])
    if set(arms)!=requested:raise ValueError("No complete blocks yet")
    if partial:
        keys=set.intersection(*(set(block) for block in arms.values()))
    else:
        assert all(set(v)==keys for v in arms.values())
        trials={k[2] for k in keys}
        assert keys=={(d,t,j) for d,t in scores for j in trials}
    return scores,arms,{k:len(v)==1 for k,v in first.items()},sorted(keys),plans

def analyze(names,tag,partial=False):
    meta,rows,starts,allkeys,plans=alignment(names,partial)
    out=dict(names=names,signature={k:hashlib.sha256((RESULTS/"live"/k/"plan.json").read_bytes()).hexdigest()
                 for k in names},trials=sorted({t[2] for t in allkeys}),supports={})
    records=[]
    for domain in ("both","retail","airline"):
        keys=[t for t in allkeys if domain=="both" or domain==t[0]]
        if not keys:continue
        values={arm:[task_stats(block[k],meta[k[:2]]) for k in keys] for arm,block in rows.items()}
        boot=Bootstrap([(k[0],meta[k[:2]]["user"]) for k in keys])
        match=np.array([starts[k] for k in keys],int)
        result=dict(clusters=boot.count,n=len(keys),same_starts=int(sum(match)),arms={})
        fitted={}
        for arm,vs in values.items():
            x=lambda c:np.array([v[c] for v in vs])
            totals={k:sum(v[k] for v in vs) for k in sorted(set().union(*(set(v) for v in vs)))}
            fitted[arm]={m:boot.fit(x(a),x(b),100.) for m,(a,b) in RATES.items()}
            fitted[arm].update({m:boot.fit(x(a),x(b)) for m,(a,b) in MEANS.items()})
            fitted[arm]["same_start_reward"]=boot.fit(x("success")*match,match,100)
            ttfts=[s["ttft_ms"] for k in keys for s in rows[arm][k]["rows"] if "ttft_ms" in s and not s.get("empty")]
            result["arms"][arm]=dict(totals=totals,metrics={j:v.as_json() for j,v in fitted[arm].items()},
                                  ttft_dist=describe(ttfts),wall_dist=describe(x("wall_ms")),agent_dist=describe(x("agent_ms")))
            counts=defaultdict(list)
            for k,v in zip(keys,vs):
                counts[k[:2]].append(v["success"])
                if domain=="both":
                    records.append(dict(domain=k[0],task=k[1],user=meta[k[:2]]["user"],trial=k[2],arm=arm,**v))
            repeats={len(v) for v in counts.values()}
            if len(repeats)==1 and not partial:
                kboot=Bootstrap([(d,meta[d,t]["user"]) for d,t in counts])
                rate={}
                for power in (1,2,3,4,8):
                    if power>min(repeats):continue
                    rate[str(power)]=kboot.fit([comb(sum(ns),power)/comb(len(ns),power) for ns in counts.values()],scale=100).as_json()
                result["arms"][arm]["pass_k"]=rate
            print(domain,arm,totals["success"],len(keys),totals["db_success"],totals["db_goal"],
                    totals["transfer"],totals["max_steps"],round(fitted[arm]["ttft_ms"].mean,2),
                    round(fitted[arm]["wall_ms"].mean),flush=True)
        pairs=PAIRS+[(a,a.partition("+")[0]) for a in values if "+" in a]
        result["pairs"]=paired(fitted,pairs,("ttft_ms","agent_ms","wall_ms","prompt_new","whole","steps","agent_step","prefill_ms"),
                        ("reward","db_reward","usable_reward","transfer_rate","receipt_repeat_rate","same_start_reward"))
        for a,b in pairs:
            k=a+"__"+b
            if k in result["pairs"]:
                diff=[i["success"]-j["success"] for i,j in zip(values[a],values[b])]
                result["pairs"][k].update(wins=diff.count(1),losses=diff.count(-1),ties=diff.count(0))
        out["supports"][domain]=result
    if not partial:
        write(ANALYSIS/f"live_{tag}.json",out)
        with (ANALYSIS/f"live_{tag}.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,list(dict.fromkeys(k for row in records for k in row)),restval=0)
            writer.writeheader()
            writer.writerows(records)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",nargs="+")
    p.add_argument("--tag")
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    analyze(a.runs,a.tag or a.runs[0],a.partial)
