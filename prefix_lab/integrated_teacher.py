"""Matched real generation on one fixed teacher trajectory per original τ-bench task."""
from __future__ import annotations
from time import perf_counter as clock
import argparse
import re
import json
import subprocess
from pathlib import Path
from contextlib import ExitStack
import torch

from integrated_data import primary,steps,archive,decision,DOMAINS,HISTORY
from integrated_runtime import create as strategy, METHODS as SPECS,worker_class,load_heads
from integrated_agent import ms,sha_request,canonical
from integrated_kv import Native,Worker,Book,Capacity
from integrated_history import action_of,CAP,GEN
from integrated_plan import routing,OUT,ROOT,read
from integrated_live import save_contract,schedule,fingerprint,stable_seed,SEED,record_key
from data import sha,dump

DEFAULT=("full","hint","balanced","single","static","flat","mask","late","partition","scoped",
         "direct","top3","compact","expanded","window","anchors","checkpoint",
         "ledger","ledgeronce","ledgerturn","ledgerquiet","ledger3","ledgerwide","union")
SELECTORS=("generated","generated3","lexical","lexical3","hidden","fusion","fusion3","nofocus","policy")
SHARE=("full","hint","balanced","ledger","ledger3","sharedfull","sharedall","sharedsig","sharedsigall",
       "sharedsignone","sharedreg","sharedreg3","sharedregpure")
PATH=OUT/"teacher"

def monitor():
    flags=["temperature.gpu","clocks.current.graphics","power.draw","memory.used","clocks_event_reasons.sw_thermal_slowdown"]
    try:
        data=subprocess.check_output(["nvidia-smi","--query-gpu="+",".join(flags),"--format=csv,noheader,nounits"],
                              text=True,timeout=5,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).splitlines()[0]
        return dict(zip(flags,data.split(", ")))
    except (OSError,subprocess.SubprocessError,IndexError):return {}

def extra_sources():
    return {n:sha(Path(__file__).with_name(n+".py")) for n in
            ("integrated_data","integrated_methods","integrated_ledger","integrated_teacher","latent_policy",
             "integrated_runtime","integrated_shared","integrated_shared_embed","integrated_shared_train",
             "orchestrate_model","orchestrate_data")}

def resume(file):
    seen=set()
    if file.exists():
        with file.open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                k=record_key(row)
                if k in seen:raise ValueError("Duplicate record")
                seen.add(k)
    return seen

def replay_episode(base,w,planner,ep,arm,trial,check=False):
    r=routing(ep.domain,ep.fold)
    t0=clock()
    who=strategy(base,w,r,arm,planner,verify=check)
    rows=[]
    extra=0.
    for idx,new,ref in ep.decisions():
        for m in new:who.observe(m)
        known=bool(ref.get("tool_calls"))
        if check:
            base.index=idx
        name,args,row=who.act(known=known,route_only=not known)
        row.update(index=idx,known=known)
        if known:
            # Do not materialize a reference function name or its arguments until after the call.
            n,a=action_of(ref)
            y=r.names.index(n)
            active=row.get("active",row["order"])
            hit=y in active
            row.update(gold=y,covered=hit,name_ok=name==n,exact=name==n and canonical(a)==canonical(args),
                       suggested=row.get("top")==y,valid=name is not None,args_hash=sha_request(canonical(args)))
            assert name is None or r.names.index(name) in active
            assert not row["exact"] or row["name_ok"] and row["covered"]
            row["interval_ms"]=row["agent_ms"]+extra
            extra=0.
        else:extra+=row["agent_ms"]
        rows.append(row)
    wall=ms(t0)
    return dict(domain=ep.domain,fold=ep.fold,task=ep.task,user_cluster=ep.user,episode=ep.ordinal,
                arm=arm,trial=trial,steps=len(rows),calls=sum(x["known"] for x in rows),
                wall_ms=wall,agent_ms=sum(x["agent_ms"] for x in rows),rows=rows)

def run(name,arms,domains,ids,trials):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",name):raise ValueError(name)
    start=clock()
    idx={d:sorted(primary(d)) if ids is None else ids for d in domains}
    jobs=list(schedule(idx,arms,trials))
    if len(jobs)!=len(set(jobs)):raise ValueError("Duplicate jobs")
    p=PATH/name
    contract=dict(arms={k:vars(SPECS[k]) for k in arms},domains=domains,ids=ids,trials=trials,
        protocol="teacher replay, gpt-4o trial 0, next call known",seed=SEED,temperature=0,
        jobs=len(jobs),schedule_hash=sha_request(canonical(jobs)),
        source={f.name:sha(f) for d in domains for f in HISTORY.glob("gpt-4o-"+d+".json")},
        signature=fingerprint(domains),extras=extra_sources(),heads=load_heads(arms,domains))
    save_contract(p,contract)
    for d in domains:
        for f in {primary(d)[i].fold for i in idx[d]}:routing(d,f)
    file=p/"episodes.jsonl"
    seen=resume(file)
    assert seen<=set(jobs)
    if seen==set(jobs):print("Complete",len(jobs));return
    need_planner=any(SPECS[a].gate in ("name","names") for a in arms)
    with ExitStack() as stack:
        base=stack.enter_context(Native(ctx=8192,batch=1024))
        w=stack.enter_context(worker_class(arms)(base,CAP,4))
        planner=stack.enter_context(Worker(base,CAP,1)) if need_planner else None
        for k in ("balanced","generated") if need_planner else ("balanced",):
            warm=strategy(base,w,routing(domains[0],primary(domains[0])[idx[domains[0]][0]].fold),k,planner)
            warm.observe(dict(role="user",content="Can you get the details of my order?"))
            warm.act(known=True,limit=4)
        print("warm",round(ms(start)),len(seen),len(jobs),flush=True)
        t=clock()
        with file.open("a",encoding='utf8',newline="\n") as f,(p/"hardware.jsonl").open("a",encoding="utf8") as hw:
            sampled=-1.
            for j,k in enumerate(jobs,1):
                if k in seen:continue
                d,i,trial,arm=k
                if sampled<0 or clock()-sampled>=45:
                    hw.write(dump(dict(before=j,elapsed=round(clock()-t,2),hardware=monitor()))+"\n")
                    hw.flush()
                    sampled=clock()
                log=replay_episode(base,w,planner,primary(d)[i],arm,trial)
                assert record_key(log)==k
                f.write(dump(log)+"\n")
                f.flush()
                print(j,len(jobs),d,i,trial,arm,log["calls"],sum(x.get("exact",False) for x in log["rows"]),
                      round(log["agent_ms"]),round(clock()-t),flush=True)
    assert resume(file)==set(jobs)

class _Base:
    """For alignment tests only. Never used for reported timings or generations."""
    def __init__(self,d):
        import numpy as np
        from integrated_data import LATENT
        self.x=np.load(LATENT/d/"incremental.npy",mmap_mode="r")
        self.capacity=8192
        self.limit=1024
    def begin(self):self.used=0
    def push(self,delta,where):
        self.used+=len(delta)
        return self.x[self.index:self.index+1].copy()

class _Worker:
    def reset(self,mode="append"):self.book=Book(CAP,4,mode)
    def generate(self,key,ids,static,commit,grammar,limit):
        a=self.book.place(key,ids,static,commit,limit+32)
        if key[0]=="planning":
            n=grammar.split("name ::= ")[1].split(" | ")[0]
            text=",".join([json.loads(n)]*key[-1])
        else:text=""
        return text,dict(a,input_hash=sha_request(str(ids)),first_ms=0.,exhausted=False,generated=0,infer_ms=0.)

def check_layouts(arms,domains,ids):
    # No result files. Isolate layout preparation and causal routing from physical measurements.
    for d in domains:
        w=_Worker()
        planner=_Worker()
        fake=_Base(d)
        source=archive(d)
        n=0
        for i in ids or [0,1,4]:
            ep=primary(d)[i]
            records={}
            for tag in arms:
                rs=replay_episode(fake,w,planner,ep,tag,0,True)
                records[tag]=[a for a in rs["rows"] if a["known"]]
                n+=rs["calls"]
                for row in records[tag]:
                    idx=row["index"]
                    if SPECS[tag].gate=="soft":
                        assert row["top"]==decision(source,idx).top
                    if SPECS[tag].gate=="hidden":
                        assert row["proto"]==decision(source,idx).proto
            if "balanced" in records:
                for tag in {"static","single","flat","ledger","mask","late","ledgeronce"}&set(records):
                    for a,b in zip(records["balanced"],records[tag]):
                        assert set(a["order"])==set(b["order"])
                        if tag in ("static","single"):assert a["input_hash"]==b["input_hash"]
        print("CPU layout check only",d,len(arms),n,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--name")
    p.add_argument("--suite",choices=("core","select","both","shared"),default="core")
    p.add_argument("--arms",nargs="+",choices=sorted(SPECS))
    p.add_argument("--domains",nargs="+",default=list(DOMAINS))
    p.add_argument("--ids",nargs="+",type=int)
    p.add_argument("--trials",nargs="+",type=int,default=[0])
    p.add_argument("--check-layouts",action="store_true")
    a=p.parse_args()
    arms=a.arms or {"core":DEFAULT,"select":SELECTORS,"both":DEFAULT+SELECTORS,"shared":SHARE}[a.suite]
    if a.check_layouts:check_layouts(arms,a.domains,a.ids)
    else:
        if not a.name:p.error("--name is required to save a GPU measurement")
        run(a.name,arms,a.domains,a.ids,a.trials)
