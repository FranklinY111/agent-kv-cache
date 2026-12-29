"""Run paired closed-loop τ-bench episodes with isolated local simulation and physical KV."""
from __future__ import annotations
import argparse
import json
import random
import re
from pathlib import Path
from time import perf_counter as clock
from collections import Counter

from integrated_plan import OUT, LATENT, ROOT, routing, torch, sha
from integrated_agent import ARMS, Agent, Worker, Native, ms, sha_request, canonical
from integrated_env import LocalCustomer, make_env, task_index, Action, REV
from integrated_history import msg, encode, ASSIST, as_message
from integrated_kv import Capacity
from data import dump, MODEL, EXE

CUSTOMER_LIMIT=192
CUSTOMER_TEMP=.5
MAX_STEPS=30
SEED=42
SOURCES=["integrated_env","integrated_plan","integrated_history","integrated_agent","integrated_kv",
         "integrated_live","latent_native","latent_shared","latent_subagent","latent_infer","latent_embed",
         "latent_train","latent_sets","latent_exec","orchestrate_layout","data"]

def fingerprint(domains):
    code={f:sha(Path(__file__).with_name(f+".py")) for f in SOURCES}
    assets={}
    for path in (MODEL,EXE.parent/"llama.dll",LATENT/"diagnostics.json"):
        assets[path.name]=sha(path)
    for d in domains:
        for f in range(5):
            for p in (OUT/"plans"/d/f"fold{f}.json",LATENT/d/f"model{f}.pt",
                      ROOT/"scoped"/d/f"fold{f}.npz"):
                assets[str(p.relative_to(ROOT).as_posix())]=sha(p)
        assets[d+"-thresholds"]=sha(LATENT/"stream_fusion"/(d+".json"))
    return dict(code=code,assets=assets,revision=REV)

def stable_seed(*items):
    return int(sha_request(canonical(items))[:8],16)%(2**32-1)


class Simulator:
    """The private task prompt reaches only this worker."""
    def __init__(self,worker,seed):
        self.w=worker
        self.w.reset("append")
        self.seed=seed
        self.rows=[]
        self.spent=0.
    def __call__(self,messages):
        start=clock()
        assert messages[0]["role"]=="system"
        root=encode(msg("system",messages[0]["content"]))
        parts=[encode(msg(m["role"],m["content"])) for m in messages[1:]]
        tail=encode(ASSIST)
        cut=0
        while len(root)+sum(map(len,parts))+len(tail)+CUSTOMER_LIMIT+32>self.w.capacity and len(parts)>2:
            parts=parts[2:]
            cut+=2
        current=root+sum(parts,[])
        seed=stable_seed(self.seed,len(self.rows))
        text,s=self.w.generate(("sim",),current+tail,len(root),len(current),
                           limit=CUSTOMER_LIMIT,temp=CUSTOMER_TEMP,seed=seed)
        self.rows.append(dict(seed=seed,hash=sha_request(text),generated=s["generated"],fresh=s["fresh"],
                         empty=s["empty"],exhausted=s["exhausted"],omitted=cut))
        self.spent+=ms(start)
        return text


def run_episode(base,worker,customer,e,router,index,tag,trial,split,debug=False):
    assert not debug or split=="dev"
    seed=stable_seed(SEED,split,router.domain,index,trial)
    sim=Simulator(customer,seed)
    e.user=LocalCustomer(sim)
    start=clock()
    agent=Agent(base,worker,router,ARMS[tag],verify=debug)
    rows=[]
    end="max_steps"
    reward=0.
    db=outputs=None
    error_count=0
    try:
        obs=e.reset(index).observation
        agent.observe(dict(role="user",content=obs))
        if debug:print("usr",obs[:190],flush=True)
        for step in range(MAX_STEPS):
            n,a,row=agent.act()
            if debug:
                print(f"{step} p={row.get('call_score',0):.2f} {row['fresh']}/{row['total']} {row['ttft_ms']:.0f}ms",
                      n,str(a)[:192],flush=True)
            rows.append(row)
            if n is None:
                end="invalid"
                break
            submitted=as_message(n,a)
            row["args_hash"]=sha_request(canonical(a))
            ans=e.step(Action(name=n,kwargs=a))
            obs=ans.observation
            row["receipt_hash"]=sha_request(obs)
            row["error"]=bool(n!="respond" and obs.lstrip().lower().startswith(("error","unknown action")))
            error_count+=int(row["error"])
            if debug:print("usr" if n=="respond" else "env",obs[:125],flush=True)
            if ans.done:
                reward=ans.reward
                end="stop" if n=="respond" else "transfer"
                info=ans.info.reward_info.info
                db=getattr(info,"r_actions",None)
                outputs=getattr(info,"r_outputs",None)
                break
            agent.observe(submitted)
            agent.observe(dict(role="user",content=obs) if n=="respond"
                          else dict(role="tool",name=n,content=obs))
    except (Capacity,OverflowError) as ex:
        end="overflow"
        if debug:print(ex,flush=True)
    wall=ms(start)
    spent=sum(r["agent_ms"] for r in rows)
    return dict(domain=router.domain,fold=router.fold,task=index,arm=tag,trial=trial,
             reward=reward,db=db,outputs=outputs,end=end,steps=len(rows),errors=error_count,
             first_user=sim.rows[0]["hash"] if sim.rows else None,user=sim.rows,user_ms=sim.spent,
             agent_ms=spent,wall_ms=wall,other_ms=wall-sim.spent-spent,rows=rows)


def schedule(indices,arms,trials):
    for trial in trials:
        tasks=[(d,i) for d,items in indices.items() for i in items]
        random.Random(stable_seed(SEED,"order",trial)).shuffle(tasks)
        for d,i in tasks:
            choices=list(arms)
            random.Random(stable_seed(SEED,d,i,trial)).shuffle(choices)
            for a in choices:
                yield d,i,trial,a

def record_key(r):
    return r["domain"],r["task"],r["trial"],r["arm"]

def save_contract(folder,config):
    folder.mkdir(exist_ok=True,parents=True)
    p=folder/"plan.json"
    if p.exists():
        if json.loads(p.read_bytes())!=config:raise RuntimeError("Contract changed. Choose a new run name")
    else:p.write_text(json.dumps(config,indent=2)+"\n",encoding="utf8")

def restore(p):
    completed={}
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for line in f:
                row=json.loads(line)
                k=record_key(row)
                assert k not in completed
                completed[k]=row["first_user"]
    return completed


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--domains",nargs="+",default=["retail","airline"])
    parser.add_argument("--arms",nargs="+",choices=sorted(ARMS),default=["full","balanced"])
    parser.add_argument("--split",choices=["test","dev"],default="test")
    parser.add_argument("--trials",nargs="+",type=int,default=[0])
    parser.add_argument("--ids",nargs="+",type=int)
    parser.add_argument("--debug",action="store_true")
    a=parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+",a.name):raise ValueError("Invalid run name")
    if a.debug and a.split!="dev":raise ValueError("Preview is development-only")
    if a.split=="dev":a.domains=["retail"]
    folder=OUT/"live"/a.name
    envs={d:make_env(d,a.split) for d in a.domains}
    idx={d:task_index(d) if a.split=="test" else {i:(0,0) for i in range(len(envs[d].tasks))}
         for d in a.domains}
    indices={d:list(idx[d]) if not a.ids else a.ids for d in a.domains}
    if a.split=="test":
        indices={d:sorted(x) for d,x in indices.items()}
    jobs=list(schedule(indices,a.arms,a.trials))
    assert len(set(jobs))==len(jobs)
    save_contract(folder,dict(arguments=vars(a),signature=fingerprint(a.domains),seed=SEED,
       customer_limit=CUSTOMER_LIMIT,customer_temp=CUSTOMER_TEMP,customer_top_p=.9,max_steps=MAX_STEPS,
       design={k:vars(ARMS[k]) for k in a.arms},schedule_hash=sha_request(canonical(jobs)),jobs=len(jobs)))
    path=folder/"episodes.jsonl"
    done=restore(path)
    assert set(done)<=set(jobs)
    beginnings={k[:3]:v for k,v in done.items()}
    if len(done)==len(jobs):print("Complete",len(done));return
    t0=clock()
    for d in a.domains:
        for f in sorted(set(idx[d][i][0] for i in indices[d])):routing(d,f)
    print("ready",len(jobs),len(done),round(ms(t0)),flush=True)
    with Native(ctx=8192,batch=1024) as base,Worker(base,16384,4) as w,Worker(base,16384,1) as sim:
        # Warm the model and grammar paths. No positions survive the episode reset.
        r=routing(a.domains[0],idx[a.domains[0]][indices[a.domains[0]][0]][0])
        warm=Agent(base,w,r,ARMS["balanced"])
        warm.observe(dict(role="user",content="Hello!"))
        warm.act(limit=4)
        t=clock()
        print("warm",round(ms(t0)),flush=True)
        with path.open("a",encoding="utf8",newline="\n") as file:
            for j,k in enumerate(jobs,1):
                if k in done:continue
                d,i,trial,arm=k
                r=routing(d,idx[d][i][0])
                if a.debug:print("start",k,flush=True)
                record=run_episode(base,w,sim,envs[d],r,i,arm,trial,a.split,a.debug)
                initial=record["first_user"]
                record["paired_start"]=bool(initial==beginnings.setdefault(k[:3],initial))
                file.write(dump(record)+"\n")
                file.flush()
                print(j,len(jobs),d,i,trial,arm,record["steps"],record["end"],
                      int(record["reward"]),round(record["wall_ms"]),round(clock()-t),flush=True)
    assert len(restore(path))==len(jobs)

if __name__=="__main__":main()
