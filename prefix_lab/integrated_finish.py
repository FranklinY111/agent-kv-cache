"""Resume the frozen primary study. Fail closed on an unrepresentable simulator receipt."""
from __future__ import annotations
import json
from types import SimpleNamespace
from pydantic import ValidationError
from integrated_live import (OUT,torch,make_env,task_index,routing,restore,schedule,sha_request,canonical,
         fingerprint,Native,Worker,Agent,ARMS,run_episode,dump,SEED,record_key)

class CheckedEnv:
    def __init__(self,base):
        self.env=base
        self.failed=False
    @property
    def user(self):return self.env.user
    @user.setter
    def user(self,v):self.env.user=v
    def reset(self,i):
        self.failed=False
        return self.env.reset(i)
    def step(self,action):
        try:return self.env.step(action)
        except ValidationError as err:
            issues=err.errors()
            if not (action.name=="send_certificate" and err.title=="EnvResponse"
                    and len(issues)==1 and issues[0]["loc"]==("observation",)
                    and issues[0].get("input",0) is None):raise
            self.failed=True
            # Never continue after this simulator failure or manufacture success.
            return SimpleNamespace(done=True,reward=0.,observation="Error: missing simulator receipt",
                                   info=SimpleNamespace(reward_info=SimpleNamespace(info=None)))

def main():
    torch.set_num_threads(1)
    root=OUT/"live"/"primary"
    plan=json.loads((root/"plan.json").read_bytes())
    a=plan["arguments"]
    domains=a["domains"]
    assert a["split"]=="test" and plan["seed"]==SEED and plan["signature"]==fingerprint(domains)
    assert plan["design"]=={k:vars(ARMS[k]) for k in a["arms"]}
    mapping={d:task_index(d) for d in domains}
    jobs=list(schedule({d:sorted(m.keys()) for d,m in mapping.items()},a["arms"],a["trials"]))
    assert plan["jobs"]==len(jobs) and plan["schedule_hash"]==sha_request(canonical(jobs))
    path=root/"episodes.jsonl"
    done=restore(path)
    starts={k[:3]:v for k,v in done.items()}
    assert set(done)<=set(jobs)
    if len(jobs)==len(done):print("complete",len(done));return
    for d in domains:
        for f in range(5):routing(d,f)
    envs={d:CheckedEnv(make_env(d)) for d in domains}
    with Native(ctx=8192,batch=1024) as b,Worker(b,16384,4) as w,Worker(b,16384,1) as sim:
        warm=Agent(b,w,routing("retail",mapping["retail"][0][0]),ARMS["balanced"])
        warm.observe(dict(role="user",content="Hello!"))
        warm.act(limit=4)
        with path.open("a",encoding="utf8",newline="\n") as file:
            for j,k in enumerate(jobs,1):
                if k in done:continue
                d,i,trial,tag=k
                e=envs[d]
                row=run_episode(b,w,sim,e,routing(d,mapping[d][i][0]),i,tag,trial,"test")
                if e.failed:row.update(end="env_error",error_type="send_certificate_missing_receipt")
                assert record_key(row)==k
                row["paired_start"]=row["first_user"]==starts.setdefault(k[:3],row["first_user"])
                file.write(dump(row)+"\n")
                file.flush()
                print(j,d,i,tag,row["end"],row["reward"],flush=True)
    assert len(restore(path))==len(jobs)

if __name__=="__main__":main()
