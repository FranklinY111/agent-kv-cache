"""Isolated provenance check. Replay logged actions, users and scores outside every policy."""
from __future__ import annotations
from math import comb
from collections import Counter,defaultdict
from time import perf_counter
import copy
import json
from integrated_env import OUT,make_env,Action,LocalCustomer,REV
from integrated_history import action_of
from integrated_state import Evidence,WRITES,is_error
from data import write

def same(a,b):
    if a==b:return True
    try:return json.loads(a)==json.loads(b)
    except (TypeError,ValueError):return False

def power(rows,k,field="reward"):
    tasks=defaultdict(list)
    for r in rows:tasks[(r['domain'],r["task"])].append(int(r[field]))
    return sum(comb(sum(v),k)/comb(len(v),k) for v in tasks.values())/len(tasks)

def audit_file(d,path):
    e=make_env(d)
    saved=json.loads(path.read_bytes())
    domain=json.loads((OUT/"environment.json").read_bytes())["domains"][d]
    records=[]
    for i,row in enumerate(saved):
        index=row["task_id"]
        task=e.tasks[index].model_dump()
        observed=row["info"]["task"]
        data=domain["records"][index]
        assert data["task"]==index and task["user_id"]==observed["user_id"]
        roles=row["traj"]
        assert roles[0]['role']=="system" and roles[1]['role']=="user" and len(roles)%2==0
        scripted=iter(m["content"] for m in roles if m["role"]=="user")
        e.user=LocalCustomer(lambda _m:next(scripted))
        first=e.reset(index).observation
        assert first==roles[1]["content"]
        ev=Evidence(d)
        ev.hear(first)
        reward=0.
        terminal=False
        end="exhausted"
        z=Counter()
        invalid=Counter()
        outputs=set()
        for j in range(2,len(roles),2):
            if terminal:
                z["after_stop"]+=1
                break
            m,next_message=roles[j:j+2]
            assert m["role"]=="assistant"
            n,a=action_of(m)
            if not n:n,a="respond",{"content":m.get("content") or ""}
            if n in WRITES[d]:
                z["writes"]+=1
                reason=ev.validate(n,a)
                if reason:invalid[reason]+=1
            signature=(n,json.dumps(a,ensure_ascii=True,sort_keys=True))
            if signature in outputs:z["repeats"]+=1
            outputs.add(signature)
            ans=e.step(Action(name=n,kwargs=copy.deepcopy(a)))
            terminal=ans.done
            if terminal:
                reward=float(ans.reward)
                end="stop" if n=="respond" else "transfer"
            obs=ans.observation
            if n=="respond":
                assert next_message["role"]=="user" and obs==next_message["content"]
            else:
                assert next_message["role"]=="tool" and next_message["name"]==n
                z["calls"]+=1
                z["errors"]+=int(is_error(obs))
                z["different_receipt"]+=int(not same(obs,next_message["content"]))
            ev.sent(n,a,obs)
        records.append(dict(domain=d,task=index,user=data["user"],trial=row["trial"],recorded=row["reward"],reward=reward,
                        same_task=task==observed,changed_fields=[k for k in observed if observed[k]!=task.get(k)],
                        db_change=data["db_change"],requires_output=data["requires_output"],ref_transfer=data["ref_transfer"],
                        end=end,steps=(len(roles)-2)//2,counters=dict(z),additional_check=dict(invalid)))
        if i%100==0:print(path.name,i,len(saved),flush=True)
    counts=Counter()
    stricter=Counter()
    for r in records:
        counts.update(r["counters"])
        stricter.update(r["additional_check"])
    return dict(domain=d,source=path.name,episodes=len(records),tasks=len(e.tasks),
                recorded_hits=sum(r["recorded"] for r in records),replayed_hits=sum(r["reward"] for r in records),
                mismatches=sum(r["recorded"]!=r["reward"] for r in records),
                different_tasks=sum(not r["same_task"] for r in records),
                end=dict(Counter(r["end"] for r in records)),counts=dict(counts),extra_check=stricter,
                pass_k={str(k):power(records,k) for k in [1,2,4]},records=records)

if __name__=="__main__":
    t=perf_counter()
    base=OUT/"source_audit"
    for d in ("airline","retail"):
        for path in sorted((OUT.parent/"partition_inputs"/"history").glob("*-"+d+".json")):
            out=audit_file(d,path)
            write(base/path.name,out)
            print(path.name,round(perf_counter()-t),out["mismatches"],out["different_tasks"],out['counts'],flush=True)
