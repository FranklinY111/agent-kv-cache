"""Additional local, separately identified τ-bench arms. No hidden labels enter the execution path."""
from __future__ import annotations
import json
from pathlib import Path
import re
import argparse
from time import perf_counter as clock
import torch
from integrated_runtime import METHODS,OFFLINE_ONLY,create,load_heads,worker_class
from integrated_live import (Simulator,SEED,MAX_STEPS,CUSTOMER_LIMIT,CUSTOMER_TEMP,Action,LocalCustomer,stable_seed,
    as_message,ms,sha_request,canonical,OUT,Native,Worker,Capacity,make_env,task_index,schedule,fingerprint,
    save_contract,restore,record_key,routing)
from integrated_teacher import monitor,extra_sources
from integrated_state import Evidence,AnnotatedWorker,WRITES,is_error
from data import sha,dump

def details(arm):
    tag,_,intervention=arm.partition("+")
    if tag not in METHODS or tag in OFFLINE_ONLY:raise ValueError("No live execution: "+tag)
    if intervention not in ("","memory","guard","approval"):raise ValueError(intervention)
    return tag,intervention

def episode(base,w,customer,e,r,task,arm,trial,split):
    tag,control=details(arm)
    guard=control in ("guard","approval")
    use_memory=control in ("guard","memory")
    seed=stable_seed(SEED,split,r.domain,task,trial)
    sim=Simulator(customer,seed)
    e.user=LocalCustomer(sim)
    t=clock()
    state=Evidence(r.domain)
    worker=AnnotatedWorker(w,state) if use_memory else w
    actor=create(base,worker,r,tag,verify=split=="dev")
    rows=[]
    reward=0.
    db=outputs=None
    end="max_steps"
    errors=0
    try:
        obs=e.reset(task).observation
        state.hear(obs)
        actor.observe(dict(role="user",content=obs))
        for step in range(MAX_STEPS):
            before=clock()
            commit=state.commit() if guard else None
            latency=ms(before)
            if commit is not None:
                # Consume the actual user approval in both the transcript and probe.
                _,_,cost=actor.act(route_only=True)
                name,args,signature=commit
                row=dict(cost,action=name,commit=signature,version=state.rev,output_hash=sha_request(canonical([name,args])),
                         generated=0,fresh=0,match=0,total=0,deterministic=True,agent_ms=ms(before))
            else:
                name,args,row=actor.act()
                row.update(model_action=name,deterministic=False)
                if name:
                    row["proposal_hash"]=sha_request(canonical(args))
                    if guard:
                        name,args,audit=state.intercept(name,args)
                        row.update(audit)
                row["ttft_ms"]+=latency
                row.update(agent_ms=ms(before),action=name)
            rows.append(row)
            if name is None:
                end="invalid"
                break
            if name in WRITES[r.domain]:
                row["write"]=True
                row["precheck"]=state.validate(name,args)
                if guard:
                    assert commit is not None and not row["precheck"]
                    assert len(rows)>1 and rows[-2].get("preview")==row["commit"]
            submission=as_message(name,args)
            row["args_hash"]=sha_request(canonical(args))
            row["sent_hash"]=sha_request(canonical([name,args]))
            # The only environment dispatch. No direct access to an env database.
            response=e.step(Action(name=name,kwargs=args))
            obs=response.observation
            row["receipt_hash"]=sha_request(obs)
            row["error"]=name!="respond" and is_error(obs)
            errors+=int(row["error"])
            update=clock()
            state.sent(name,args,obs)
            row.update(streak=state.streak,repeated_user=state.repeat_user,
                       state_revision=state.rev,update_ms=ms(update))
            row["agent_ms"]+=row["update_ms"]
            if response.done:
                end="stop" if name=="respond" else "transfer"
                reward=response.reward
                info=response.info.reward_info.info
                db=getattr(info,"r_actions",None)
                outputs=getattr(info,"r_outputs",None)
                break
            actor.observe(submission)
            actor.observe(dict(role="user",content=obs) if name=="respond" else dict(role="tool",name=name,content=obs))
    except (Capacity,OverflowError):
        end="overflow"
    wall=ms(t)
    agent=sum(s["agent_ms"] for s in rows)
    return dict(domain=r.domain,fold=r.fold,task=task,arm=arm,trial=trial,
           reward=reward,db=db,outputs=outputs,end=end,steps=len(rows),errors=errors,
           first_user=sim.rows[0]["hash"] if sim.rows else None,user=sim.rows,user_ms=sim.spent,
           agent_ms=agent,wall_ms=wall,other_ms=wall-sim.spent-agent,rows=rows,state=dict(state.notes))

def main():
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",required=True)
    ap.add_argument("--arms",nargs="+",required=True)
    ap.add_argument("--trials",nargs="+",type=int,default=[0])
    ap.add_argument("--split",choices=["dev","test"],default="test")
    ap.add_argument("--ids",nargs="+",type=int)
    ap.add_argument("--domains",nargs="+",default=["retail","airline"])
    a=ap.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+",a.name):raise ValueError("Invalid run name")
    if a.split=="dev":a.domains=["retail"]
    tags=[details(k)[0] for k in a.arms]
    path=OUT/"live"/a.name
    envs={d:make_env(d,a.split) for d in a.domains}
    idx={d:task_index(d) if a.split=="test" else {i:(0,0) for i in range(len(envs[d].tasks))} for d in a.domains}
    taskset={d:sorted(idx[d]) if not a.ids else a.ids for d in a.domains}
    jobs=list(schedule(taskset,a.arms,a.trials))
    assert len(jobs)==len(set(jobs))
    extra=extra_sources()
    for source in ("integrated_extended","integrated_state"):
        extra[source]=sha(Path(__file__).with_name(source+".py"))
    save_contract(path,dict(arguments=vars(a),seed=SEED,max_steps=MAX_STEPS,customer_limit=CUSTOMER_LIMIT,
        customer_temp=CUSTOMER_TEMP,customer_top_p=.9,jobs=len(jobs),schedule_hash=sha_request(canonical(jobs)),
        design={k:vars(METHODS[details(k)[0]]) for k in a.arms},signature=fingerprint(a.domains),
        extras=extra,heads=load_heads(tags,a.domains)))
    dest=path/"episodes.jsonl"
    done=restore(dest)
    assert set(done)<=set(jobs)
    starts={k[:3]:v for k,v in done.items()}
    if len(done)==len(jobs):print("Complete",len(jobs));return
    t=clock()
    for d in a.domains:
        for f in {idx[d][i][0] for i in taskset[d]}:routing(d,f)
    with Native(ctx=8192,batch=1024) as b,worker_class(tags)(b,16384,4) as w,Worker(b,16384,1) as customer:
        d=a.domains[0]
        r=routing(d,idx[d][taskset[d][0]][0])
        warm=create(b,w,r,"balanced")
        warm.observe(dict(role="user",content="Hello!"))
        warm.act(limit=4)
        print("warm",round(ms(t)),len(done),len(jobs),flush=True)
        t=clock()
        with dest.open("a",encoding="utf8",newline="\n") as file,(path/"hardware.jsonl").open("a",encoding="utf8") as hw:
            sample=None
            for j,k in enumerate(jobs,1):
                if k in done:continue
                if sample is None or clock()-sample>=45:
                    hw.write(dump(dict(before=j,elapsed=round(clock()-t,2),hardware=monitor()))+"\n")
                    hw.flush()
                    sample=clock()
                d,i,trial,arm=k
                record=episode(b,w,customer,envs[d],routing(d,idx[d][i][0]),i,arm,trial,a.split)
                assert record_key(record)==k
                first=record["first_user"]
                record["paired_start"]=first==starts.setdefault(k[:3],first)
                file.write(dump(record)+"\n")
                file.flush()
                print(j,len(jobs),d,i,trial,arm,record["steps"],record["end"],record["reward"],
                      round(record["wall_ms"]),round(clock()-t),flush=True)
    assert len(restore(dest))==len(jobs)

if __name__=="__main__":main()
