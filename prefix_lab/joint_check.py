"""Reconstruct every prompt, verify cache accounting, and report matched latency."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from data import dump,sha
from joint_bench import requests,scope_for,prepared,plan,GRAMMAR,LIMIT
from joint_tree import Tree,HOME,DOMAINS,read,write,digest,LCP,ROOT,END,TAIL,ASK,tokens
from joint_workload import Router
from joint_runtime import CONFIGS


def summary(rr):
    r=dict(n=len(rr))
    for key in ("app_ttft_ms","app_wall_ms","ttft_ms","wall_ms","predicted_n","prompt_n","cache_n",
                "input_n","static","tail","tools","blocks","routing_ms","prepare_ms","prompt_ms",
                "predicted_ms","ref_span_recall"):
        a=np.asarray([row[key] for row in rr],float)
        r[key]=dict(total=float(a.sum()),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.percentile(a,95)))
    for key in ("visible","all_source","exact","name_match","review","parse_ok","exhausted","fallback","offered"):
        r[key]=sum(int(row[key]) for row in rr)
    r["cache_fraction"]=r["cache_n"]["total"]/r["input_n"]["total"]
    return r


def compare(group):
    data={a:summary(rr) for a,rr in group.items()}
    gains={}
    for source in ("full","tools","domain","plain","joint"):
        if source not in data:
            continue
        for target in ("joint","clause"):
            if target not in data or source==target:
                continue
            a,b=data[source],data[target]
            assert a["n"]==b["n"] and [r["case"] for r in group[source]]==[r["case"] for r in group[target]]
            diff={}
            for k in ("app_ttft_ms","app_wall_ms"):
                diff[k]=a[k]["total"]/b[k]["total"]
                diff[k+"_wins"]=sum(x[k]>y[k] for x,y in zip(group[source],group[target]))
            gains[f"{source}_over_{target}"]=diff
    return dict(arms=data,ratios=gains)


def check(folder,tree,router):
    meta=read(folder/"plan.json")
    engine=read(folder/"engine.json")
    rows=[json.loads(s) for s in (folder/"rows.jsonl").read_text(encoding="utf8").splitlines()]
    assert meta["grammar"]==GRAMMAR and meta["limit"]==LIMIT
    assert engine["config"]==meta["config"] and engine["server_ctx"]==CONFIGS[meta["config"]][0]
    assert meta["inventory_hash"]==sha(HOME/"tree.json")
    assert meta["data_hash"]==sha(HOME/"workload"/"cases.json")
    scope=scope_for(tree,meta["scale"])
    assert list(scope)==meta["scope"]
    assert sha(Path(__file__).with_name("joint_bench.py"))==meta["version"]
    data=requests()[:len(meta["requests"])]
    assert meta["requests"]==[row["id"] for row in data]
    seq=plan(meta["arms"],data,meta["mode"],meta["seed"])
    assert len(rows)==len(data)*len(meta["arms"])
    groups=defaultdict(list)
    refnames={}
    i=0
    for j,(arm,samples) in enumerate(seq):
        old=[]
        for repeat,x in enumerate(samples):
            row=rows[i]
            i+=1
            assert (row["slot"],row["repeat"],row["case"],row["arm"])==(j,repeat,x["id"],arm)
            info,ids=prepared(tree,scope,arm,x,router)
            path=info["path"]
            assert row["path_id"]==digest(dump(path))
            assert all(row[k]==info[k] for k in ("static","predicted","tail","fallback"))
            tools={k[2:] for k in path if k.startswith("t:")}
            if arm in ("plain","joint","tools"):
                assert tools==refnames.setdefault(row["case"],tools)
            assert row["tools"]==len(tools)
            assert row["visible"]==((x["domain"]+"."+x["tool"]) in tools)
            assert row["name_match"]==(row["proposal"]==[x["domain"],x["tool"]])
            assert not row["exact"] or row["name_match"]
            required={k for source in x["docs"] for unit in tree.units[source] for k in unit}
            assert row["all_source"]==(required<=set(path))
            if arm in ("full","tools"):
                assert row["all_source"]
            if arm=="full":
                assert row["static"]==meta["full"]
            assert row["input_n"]==len(ids)==row["prompt_n"]+row["cache_n"]
            assert len(ids)+LIMIT+16<engine["ctx"]
            assert row["possible_lcp"]==LCP(old,ids)
            assert row["cache_n"]==row["possible_lcp"], (folder,arm,i,row["cache_n"],row["possible_lcp"])
            assert 0<row["app_ttft_ms"]<=row["app_wall_ms"]+.01
            old=ids
            groups[arm].append(row)
    out=dict(scale=meta["scale"],mode=meta["mode"],config=meta["config"],full=meta["full"],
             n_tools=meta["n_tools"],source_tokens=meta["source_tokens"],n_steps=len(data),
             n_rows=i,actual_lcp=True,all=compare(groups),model=engine["model"],server=engine["server"])
    if meta["mode"]=="trace" and len(data)>1:
        out["first"]=compare({a:rr[:1] for a,rr in groups.items()})
        out["after_first"]=compare({a:rr[1:] for a,rr in groups.items()})
    out["by_domain"]={d:compare({a:[r for r in rr if r["domain"]==d] for a,rr in groups.items()})
                      for d in DOMAINS if d in {x["domain"] for x in data}}
    return out


def verify_tree(tree):
    info=tree.validate()
    assert info==read(HOME/"inventory.json")
    assert json.loads(dump(tree.manifest()))==read(HOME/"tree.json")
    checked=[]
    for name,(_,raw,_) in tree.docs.items():
        path=tree.paths[name]
        original="".join(tree.nodes[k]["text"] for k in path)
        assert raw in original, name
        checked.append(name)
    for key,path in tree.paths.items():
        assert len(path)==len(set(path))
        assert set(path)==set(tree.scopes[key])
    return checked


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("runs",nargs="+")
    args=a.parse_args()
    t=Tree()
    print("Verified intact source texts",len(verify_tree(t)),flush=True)
    router=Router()
    for n in args.runs:
        directory=HOME/"runs"/n
        output=check(directory,t,router)
        write(directory/"verified.json",output)
        print(n,output["n_rows"],output["all"]["ratios"]["full_over_joint"],flush=True)
