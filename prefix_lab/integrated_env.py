"""Local adapter for unmodified, pinned Sierra Env.step and Env.calculate_reward.

Only simulated state can change. Network providers are unavailable in this adapter.
Use the official LLM user's system, reset and step with a separate local decode callback.
"""
import copy
import json
import sys
from pathlib import Path
from types import ModuleType
from collections import Counter
from hashlib import sha256

from integrated_source import HERE, REV, provision

def _offline(*args,**kw):
    raise RuntimeError("Only the local user is supported")

def _bind_official():
    provision(offline=True)
    # The top-level package re-exports API agents. Only import envs/ and types.
    if 'tau_bench' in sys.modules:
        raise RuntimeError("Use a clean interpreter for the pinned isolated benchmark")
    package=ModuleType("tau_bench")
    package.__path__=[str(HERE/"source"/"tau_bench")]
    sys.modules["tau_bench"]=package
    prior=sys.modules.get("litellm")
    stub=ModuleType("litellm")
    stub.completion=_offline
    sys.modules["litellm"]=stub
    try:
        from tau_bench.envs import get_env
        from tau_bench.envs.user import LLMUserSimulationEnv
        from tau_bench.types import Action
    finally:
        if prior is None:
            sys.modules.pop("litellm")
        else:
            sys.modules["litellm"]=prior
    return get_env,LLMUserSimulationEnv,Action

get_env,LLMUser,Action=_bind_official()
OUT=HERE.parent
DOMAINS=("retail","airline")

class LocalCustomer(LLMUser):
    def __init__(self,generate):
        self.generate=generate
        self.total_cost=0.
        self.messages=[]

    def generate_next_message(self,messages):
        content=self.generate(messages)
        self.messages.append(dict(role="assistant",content=content))
        return content


def make_env(domain,split="test"):
    env=get_env(domain,user_strategy="human",user_model="local",task_split=split,task_index=0)
    # Calculators in the original use character-restricted eval. Bound arithmetic
    # inputs too, before dispatch, so a generated exponent cannot tie up the CPU.
    cls=env.tools_map['calculate']
    class Limited:
        @staticmethod
        def invoke(data,expression):
            if not isinstance(expression,str) or len(expression)>256 or "**" in expression:
                return "Error: unsupported expression"
            return cls.invoke(data,expression)
    env.tools_map['calculate']=Limited
    return env

def task_index(domain):
    import numpy as np
    sc=OUT.parent/"scoped"/domain
    labels=np.load(sc/"steps.npz")
    rows=[r for p in sorted((OUT.parent/"partition_inputs"/"history").glob("*-"+domain+".json"))
          for r in json.loads(p.read_bytes())]
    indices,users={},{}
    for ep,r in enumerate(rows):
        ix=np.flatnonzero(labels["episode"]==ep)
        assert len(set(labels["user"][ix]))==len(set(labels["fold"][ix]))==1
        entry=(int(labels['fold'][ix[0]]),int(labels['user'][ix[0]]))
        task=r["info"]["task"]
        assert indices.setdefault(r["task_id"],entry)==entry
        assert users.setdefault(task["user_id"],entry)==entry
    e=make_env(domain)
    assert set(indices)==set(range(len(e.tasks)))
    for i,t in enumerate(e.tasks):
        assert users[t.user_id]==indices[i], (domain,i,"unmatched historical user")
    assert len(users)==len(set(users.values()))
    return indices

def digest(s):
    return sha256(s.encode()).hexdigest()


def verify_reference():
    # This routine is isolated from the policy. Never hand a reference action,
    # task, score or hidden customer instruction to the agent or its router.
    from orchestrate_layout import inventory, INPUT
    data={}
    for d in DOMAINS:
        splits=task_index(d)
        e=make_env(d)
        schemas,policy=inventory(INPUT/d)
        assert e.wiki.strip()==policy.strip()
        assert schemas=={s['function']['name']:s for s in e.tools_info}
        before=e.get_data_hash()
        records=[]
        for i,task in enumerate(e.tasks):
            e.user=LocalCustomer(lambda m:"###STOP###")
            e.reset(i)
            assert not any(a.name=="respond" for a in task.actions)
            errors=0
            for a in task.actions:
                if a.name not in e.terminate_tools:
                    observation=e.step(copy.deepcopy(a)).observation
                    errors+=int(observation.startswith("Error"))
            changed=e.get_data_hash()!=before
            # Supply expected answer text solely in this self-check for the reward function.
            if task.outputs:
                e.actions.append(Action(name="respond",kwargs={"content":" ".join(task.outputs)}))
            result=e.calculate_reward()
            records.append(dict(task=i,user=splits[i][1],fold=splits[i][0],db_change=changed,
                                requires_output=bool(task.outputs),errors=errors,reference=result.reward,
                                ref_transfer=any(a.name in e.terminate_tools for a in task.actions)))
            if i%25==0:print(d,i,len(e.tasks),flush=True)
        data[d]=dict(tasks=len(records),users=len(set(r["user"] for r in records)),
                     original=before,db_change=sum(r["db_change"] for r in records),
                     requires_output=sum(r["requires_output"] for r in records),
                     neither=sum(not (r["db_change"] or r["requires_output"]) for r in records),
                     reference_errors=sum(r["errors"] for r in records),
                     reference_checks=sum(r["reference"] for r in records),records=records)
        print(d,{k:v for k,v in data[d].items() if k!="records"},flush=True)
    a=OUT/"environment.json"
    summary=dict(revision=REV,domains=data)
    if a.exists():
        assert json.loads(a.read_bytes())==summary
    else:
        a.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    verify_reference()
